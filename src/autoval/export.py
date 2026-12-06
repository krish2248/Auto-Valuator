"""Export the trained Valuator for the static site (web/model.json) — the browser evaluates
the same LightGBM trees.   uv run python -m autoval.export"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from autoval.data import CATEGORICAL, FEATURES, LISTING_YEAR, PROCESSED, ROOT
from autoval.model import PLAYERS, Valuator

INPUT_COLS = ["make", "model", "year", "mileage", "hp", "fuel", "gear", "offer"]


def compact(node: dict[str, Any]) -> Any:
    if "leaf_value" in node:
        return round(float(node["leaf_value"]), 7)
    thr: Any
    if node["decision_type"] == "==":
        thr = [int(c) for c in str(node["threshold"]).split("||")]
    else:
        thr = float(node["threshold"])
    return [int(node["split_feature"]), thr, compact(node["left_child"]), compact(node["right_child"])]


def trees(model: Any) -> list[Any]:
    return [compact(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]


def run() -> None:
    val: Valuator = joblib.load(ROOT / "models" / "valuator.joblib")
    df = pd.read_parquet(PROCESSED)
    report = json.loads((ROOT / "reports" / "metrics.json").read_text())
    catalogue: dict[str, Any] = {}
    for make, g in df.groupby("make"):
        models = {}
        for model, h in g.groupby("model"):
            models[model] = {
                "n": len(h),
                "hp": int(h.hp.median()),
                "fuel": h.fuel.mode().iat[0],
                "gear": h.gear.mode().iat[0],
                "years": [int(h.year.min()), int(h.year.max())],
            }
        catalogue[make] = {"n": len(g), "models": models}
    # verification cases: the browser must reproduce these exactly (checked in tests/e2e)
    test = pd.read_parquet(ROOT / "data" / "test.parquet").sample(6, random_state=7)[INPUT_COLS]
    checks = []
    for car in test.to_dict("records"):
        car = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in car.items()}
        p = val.predict([car]).iloc[0]
        base, phi = val.shapley(car)
        checks.append({"car": car, "low": p.low, "likely": p.likely, "high": p.high, "base": base, "phi": phi})
    out = {
        "listingYear": LISTING_YEAR,
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "categories": val.encoder.categories,
        "conformal": val.conformal,
        "q10": trees(val.q10),
        "q50": trees(val.q50),
        "q90": trees(val.q90),
        "background": val.background.to_dict("records"),
        "players": PLAYERS,
        "catalogue": catalogue,
        "checks": checks,
        "metrics": {
            "test": report["test"],
            "deployed": report["deployed_test"],
            "interval": report["interval"],
            "data": report["data"],
        },
    }
    path = ROOT / "web" / "model.json"
    path.write_text(json.dumps(out, separators=(",", ":"), default=float))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    run()
