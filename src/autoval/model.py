"""The deployed model: LightGBM quantile regression (p10/p50/p90) on log price, made honest
with conformalized quantile regression (CQR), plus exact Shapley explanations in euros."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import factorial
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from autoval.data import CATEGORICAL, FEATURES, add_features

LGB_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 15,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "cat_smooth": 10,
    "cat_l2": 10,
    "max_cat_to_onehot": 8,
    "verbose": -1,
    "random_state": 2021,
}
N_TREES = {"point": 900, "q": 500}
# Shapley "players": what the user enters. km_per_year is derived from mileage and year.
PLAYERS = {
    "car": ["make", "model"],
    "year": ["year"],
    "mileage": ["mileage"],
    "power": ["hp"],
    "fuel": ["fuel"],
    "gearbox": ["gear"],
    "offer type": ["offer"],
}


@dataclass
class Encoder:
    categories: dict[str, list[str]] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> Encoder:
        self.categories = {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].copy()
        for c in CATEGORICAL:
            X[c] = pd.Categorical(X[c], categories=self.categories[c])
        return X


def fit_lgb(X: pd.DataFrame, y: np.ndarray, alpha: float | None) -> lgb.LGBMRegressor:
    params = dict(LGB_PARAMS)
    if alpha is None:
        m = lgb.LGBMRegressor(objective="regression", n_estimators=N_TREES["point"], **params)
    else:
        m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=N_TREES["q"], **params)
    return m.fit(X, y, categorical_feature=CATEGORICAL)


@dataclass
class Valuator:
    encoder: Encoder
    q10: lgb.LGBMRegressor
    q50: lgb.LGBMRegressor
    q90: lgb.LGBMRegressor
    conformal: float  # added on both sides of [q10, q90] in log space
    background: pd.DataFrame  # raw input rows for Shapley values

    def frame(self, cars: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(cars) if not isinstance(cars, pd.DataFrame) else cars
        return self.encoder.transform(add_features(df))

    def predict(self, cars: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
        X = self.frame(cars)
        lo = self.q10.predict(X) - self.conformal
        mid = self.q50.predict(X)
        hi = self.q90.predict(X) + self.conformal
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
        return pd.DataFrame({"low": np.exp(lo), "likely": np.exp(mid), "high": np.exp(hi)})

    def shapley(self, car: dict[str, Any]) -> tuple[float, dict[str, float]]:
        """Exact interventional Shapley values (in €) of the 7 inputs for the 'most likely' price,
        against the background listings. Returns (base value, contributions); they sum to the prediction."""
        names = list(PLAYERS)
        n = len(names)
        bg = self.background.reset_index(drop=True)
        cache: dict[frozenset[str], float] = {}
        rows = []
        subsets = [frozenset(s) for k in range(n + 1) for s in combinations(names, k)]
        for s in subsets:
            b = bg.copy()
            for p in s:
                for col in PLAYERS[p]:
                    b[col] = car[col]
            rows.append(b)
        big = pd.concat(rows, ignore_index=True)
        pred = np.exp(self.q50.predict(self.frame(big))).reshape(len(subsets), len(bg)).mean(axis=1)
        for s, v in zip(subsets, pred, strict=True):
            cache[s] = float(v)
        phi = {}
        for p in names:
            total = 0.0
            others = [q for q in names if q != p]
            for k in range(n):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                for s in combinations(others, k):
                    fs = frozenset(s)
                    total += w * (cache[fs | {p}] - cache[fs])
            phi[p] = total
        return cache[frozenset()], phi
