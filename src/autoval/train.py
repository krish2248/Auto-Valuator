"""Compare models with grouped CV, evaluate on a held-out grouped test set, calibrate the
interval, and export everything.   uv run python -m autoval.train"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from autoval.data import CATEGORICAL, FEATURES, PROCESSED, ROOT, group_key
from autoval.model import PLAYERS, Encoder, Valuator, fit_lgb

SEED = 2021
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = np.abs(y_true - y_pred)
    ss = ((y_true - y_true.mean()) ** 2).sum()
    return {
        "mae": float(err.mean()),
        "median_ae": float(np.median(err)),
        "mape": float((err / y_true).mean() * 100),
        "r2": float(1 - ((y_true - y_pred) ** 2).sum() / ss),
    }


class MedianBaseline:
    """Median listing price by make+model+age, falling back to make+model, make, everything."""

    def fit(self, df: pd.DataFrame) -> MedianBaseline:
        self.levels = [
            df.groupby(k).price.median() for k in (["make", "model", "age"], ["make", "model"], ["make"])
        ]
        self.global_ = float(df.price.median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = pd.Series(np.nan, index=df.index)
        for lvl, keys in zip(self.levels, (["make", "model", "age"], ["make", "model"], ["make"]), strict=True):
            idx = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else df[keys[0]]
            vals = pd.Series(lvl.reindex(idx).to_numpy(), index=df.index)
            out = out.fillna(vals)
        return out.fillna(self.global_).to_numpy()


def ridge() -> Any:
    ct = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC + ["age2", "log_km", "log_kw"]),
        ]
    )
    return make_pipeline(ct, Ridge(alpha=1.0))


def ridge_frame(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X["age2"] = X.age**2
    X["log_km"] = np.log1p(X.mileage)
    X["log_kw"] = np.log(X.kw)
    return X


def forest() -> Any:
    ct = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        remainder="passthrough",
    )
    return make_pipeline(ct, RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.6, n_jobs=-1, random_state=SEED))


def fit_predict(name: str, tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    y = np.log(tr.price.to_numpy())
    if name == "Median by make, model and age":
        return MedianBaseline().fit(tr).predict(te)
    if name == "Ridge regression (log price)":
        return np.exp(ridge().fit(ridge_frame(tr), y).predict(ridge_frame(te)))
    if name == "Random forest":
        return np.exp(forest().fit(tr[FEATURES], y).predict(te[FEATURES]))
    if name == "CatBoost":
        from catboost import CatBoostRegressor

        m = CatBoostRegressor(iterations=1500, learning_rate=0.08, depth=8, loss_function="RMSE", random_seed=SEED, verbose=0, cat_features=CATEGORICAL)
        return np.exp(m.fit(tr[FEATURES], y).predict(te[FEATURES]))
    enc = Encoder().fit(tr)
    alpha = 0.5 if name == "LightGBM quantile p50 (deployed)" else None
    return np.exp(fit_lgb(enc.transform(tr), y, alpha).predict(enc.transform(te)))


MODELS = [
    "Median by make, model and age",
    "Ridge regression (log price)",
    "Random forest",
    "CatBoost",
    "LightGBM (log price)",
    "LightGBM quantile p50 (deployed)",
]


def run() -> dict[str, Any]:
    df = pd.read_parquet(PROCESSED)
    groups = group_key(df)
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, groups=groups))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    report: dict[str, Any] = {
        "data": {"rows": len(df), "train": len(train), "test": len(test), "makes": int(df.make.nunique()), "models": int((df.make + df.model).nunique()), "years": [int(df.year.min()), int(df.year.max())]},
        "cv": {},
        "test": {},
    }
    # 5-fold grouped CV on the training set
    gkf = GroupKFold(n_splits=5)
    tg = group_key(train)
    for name in MODELS:
        folds = []
        for a, b in gkf.split(train, groups=tg):
            tr, va = train.iloc[a], train.iloc[b]
            folds.append(metrics(va.price.to_numpy(), fit_predict(name, tr, va)))
        report["cv"][name] = {k: float(np.mean([f[k] for f in folds])) for k in folds[0]} | {"mae_sd": float(np.std([f["mae"] for f in folds]))}
        report["test"][name] = metrics(test.price.to_numpy(), fit_predict(name, train, test))
        print(f"{name:34s} CV MAE €{report['cv'][name]['mae']:,.0f}  test MAE €{report['test'][name]['mae']:,.0f}  MAPE {report['test'][name]['mape']:.1f}%  R² {report['test'][name]['r2']:.3f}")

    # Deployed model: quantiles fitted on 85 % of train, conformal calibration on the other 15 %
    fit_idx, cal_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED + 1).split(train, groups=tg))
    fit, cal = train.iloc[fit_idx], train.iloc[cal_idx]
    enc = Encoder().fit(train)
    y = np.log(fit.price.to_numpy())
    q10, q50, q90 = (fit_lgb(enc.transform(fit), y, a) for a in (0.1, 0.5, 0.9))
    Xc, yc = enc.transform(cal), np.log(cal.price.to_numpy())
    scores = np.maximum(q10.predict(Xc) - yc, yc - q90.predict(Xc))
    n = len(scores)
    conformal = float(np.quantile(scores, min(1.0, 0.8 * (1 + 1 / n))))
    bg = train.sample(40, random_state=SEED)[["make", "model", "year", "mileage", "hp", "fuel", "gear", "offer"]].reset_index(drop=True)
    val = Valuator(enc, q10, q50, q90, conformal, bg)
    Xt, yt = enc.transform(test), test.price.to_numpy()
    raw_lo, raw_hi = np.exp(q10.predict(Xt)), np.exp(q90.predict(Xt))
    p = val.predict(test)
    report["interval"] = {
        "target": 0.8,
        "conformal_log_offset": conformal,
        "coverage_raw_quantiles": float(((yt >= raw_lo) & (yt <= raw_hi)).mean()),
        "coverage_conformal": float(((yt >= p.low) & (yt <= p.high)).mean()),
        "median_relative_width": float(np.median((p.high - p.low) / p.likely)),
    }
    report["deployed_test"] = metrics(yt, p.likely.to_numpy())
    gain = q50.booster_.feature_importance(importance_type="gain")
    report["importance_gain"] = {f: float(g / gain.sum()) for f, g in sorted(zip(FEATURES, gain, strict=True), key=lambda t: -t[1])}
    # mean |Shapley| over 150 test cars (in €)
    sample = test.sample(150, random_state=SEED)
    phis = [val.shapley(r)[1] for r in sample[["make", "model", "year", "mileage", "hp", "fuel", "gear", "offer"]].to_dict("records")]
    report["shapley_mean_abs_eur"] = {k: float(np.mean([abs(ph[k]) for ph in phis])) for k in PLAYERS}
    print("interval:", report["interval"])

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(val, ROOT / "models" / "valuator.joblib")
    test.to_parquet(ROOT / "data" / "test.parquet", index=False)
    return report


if __name__ == "__main__":
    run()
