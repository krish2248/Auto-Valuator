from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "valuator.joblib").exists(), reason="run `python -m autoval.train` first")

GOLF = {"make": "Volkswagen", "model": "Golf", "year": 2016, "mileage": 90000, "hp": 110, "fuel": "Petrol", "gear": "Manual", "offer": "Used"}


@pytest.fixture(scope="module")
def val():
    import joblib

    return joblib.load(ROOT / "models" / "valuator.joblib")


def test_range_is_ordered_and_plausible(val) -> None:
    p = val.predict([GOLF]).iloc[0]
    assert p.low <= p.likely <= p.high
    assert 5_000 < p.likely < 25_000


def test_older_and_higher_mileage_is_cheaper(val) -> None:
    newer = val.predict([GOLF | {"year": 2019, "mileage": 30000}]).iloc[0].likely
    older = val.predict([GOLF | {"year": 2012, "mileage": 180000}]).iloc[0].likely
    assert newer > older * 1.5


def test_more_power_costs_more(val) -> None:
    assert val.predict([GOLF | {"hp": 245}]).iloc[0].likely > val.predict([GOLF]).iloc[0].likely


def test_shapley_values_add_up(val) -> None:
    base, phi = val.shapley(GOLF)
    likely = val.predict([GOLF]).iloc[0].likely
    assert base + sum(phi.values()) == pytest.approx(likely, rel=1e-9)
    assert set(phi) == {"car", "year", "mileage", "power", "fuel", "gearbox", "offer type"}


def test_unknown_categories_do_not_crash(val) -> None:
    p = val.predict([GOLF | {"model": "Nonexistent"}]).iloc[0]
    assert p.likely > 0


def test_api_predict_and_validation() -> None:
    from fastapi.testclient import TestClient

    from api.main import app

    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/predict", json=GOLF)
    assert r.status_code == 200
    body = r.json()
    assert body["low"] <= body["likely"] <= body["high"]
    assert c.post("/predict", json=GOLF | {"year": 1990}).status_code == 422
    assert c.post("/predict", json=GOLF | {"make": "Trabant"}).status_code == 422


def test_cleaning_rules() -> None:
    import pandas as pd

    from autoval.data import clean

    raw = pd.DataFrame(
        {
            "mileage": [50000, 50000, 10, 900000, 60000],
            "make": ["VW", "VW", "VW", "VW", "VW"],
            "model": ["Golf", "Golf", "Golf", "Golf", None],
            "fuel": ["Gasoline", "Gasoline", "Diesel", "Diesel", "Diesel"],
            "gear": ["Manual"] * 5,
            "offerType": ["Used"] * 5,
            "price": [10000, 10000, 9000, 3000, 8000],
            "hp": [110, 110, 110, 110, 110],
            "year": [2016, 2016, 2014, 2012, 2015],
        }
    )
    log: list[tuple[str, int]] = []
    out = clean(raw, log)
    assert len(out) == 1  # duplicate, missing model, 10 km 'used' 2014 car and 900k km all removed
    assert out.fuel.iat[0] == "Petrol" and out.age.iat[0] == 5
