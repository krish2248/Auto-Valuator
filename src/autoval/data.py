"""Load and clean the AutoScout24 Germany dataset (Kaggle, CC0). Every step logs rows before/after."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "autoscout24-germany-dataset.csv"
PROCESSED = ROOT / "data" / "processed.parquet"
LISTING_YEAR = 2021  # the scrape behind the dataset was published June 2021
MIN_MAKE = 50  # makes with fewer listings are grouped as "Other"
MIN_MODEL = 15  # models with fewer listings become "<make> (other)"

FUEL_GROUPS = {
    "Gasoline": "Petrol",
    "Diesel": "Diesel",
    "Electric/Gasoline": "Hybrid",
    "Electric/Diesel": "Hybrid",
    "Electric": "Electric",
    "LPG": "Gas (LPG/CNG)",
    "CNG": "Gas (LPG/CNG)",
}
INPUTS = ["make", "model", "year", "mileage", "hp", "fuel", "gear", "offer"]
FEATURES = ["make", "model", "age", "mileage", "km_per_year", "kw", "fuel", "gear", "offer"]
CATEGORICAL = ["make", "model", "fuel", "gear", "offer"]


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW)


def clean(df: pd.DataFrame, log: list[tuple[str, int]] | None = None) -> pd.DataFrame:
    """Clean the raw data. `log` receives (step, rows after step)."""
    steps = log if log is not None else []
    steps.append(("raw", len(df)))
    df = df.dropna(subset=["model", "gear", "hp"]).copy()
    steps.append(("drop rows missing model, gearbox or power", len(df)))
    df = df.drop_duplicates()
    steps.append(("drop exact duplicate listings", len(df)))
    df = df[df.offerType != "New"]
    steps.append(("drop 'New' offers (not used cars)", len(df)))
    df = df[df.fuel.isin(FUEL_GROUPS)]
    steps.append(("drop rare/unknown fuels (Others, Ethanol, Hydrogen, '-/-')", len(df)))
    df = df[(df.price.between(500, 250_000)) & (df.mileage.between(0, 500_000)) & (df.hp.between(40, 700))]
    steps.append(("drop impossible values (price €500-250k, km <= 500k, 40-700 hp)", len(df)))
    df = df[~((df.offerType == "Used") & (df.mileage < 100) & (df.year < LISTING_YEAR - 1))]
    steps.append(("drop 'used' cars older than a year with < 100 km", len(df)))
    out = pd.DataFrame(
        {
            "make": df.make.astype(str),
            "model": df.model.astype(str),
            "year": df.year.astype(int),
            "mileage": df.mileage.astype(float),
            "hp": df.hp.astype(float),
            "fuel": df.fuel.map(FUEL_GROUPS),
            "gear": df.gear.replace({"Semi-automatic": "Automatic"}),
            "offer": df.offerType.replace({"Employee's car": "Employee's car"}),
            "price": df.price.astype(float),
        }
    ).reset_index(drop=True)
    make_counts = out.make.value_counts()
    out.loc[out.make.map(make_counts) < MIN_MAKE, "make"] = "Other"
    key = out.make + "|" + out.model
    model_counts = key.value_counts()
    rare = key.map(model_counts) < MIN_MODEL
    out.loc[rare, "model"] = out.loc[rare, "make"] + " (other)"
    steps.append((f"group makes < {MIN_MAKE} and models < {MIN_MODEL} listings", len(out)))
    return add_features(out)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age"] = (LISTING_YEAR - df["year"]).clip(lower=0).astype(float)
    df["km_per_year"] = df["mileage"] / np.maximum(df["age"], 0.5)
    df["kw"] = df["hp"] * 0.7355
    return df


def group_key(df: pd.DataFrame) -> pd.Series:
    """Listings of the same car (same make/model/year/km/power) share a group, so a re-listed car
    can't land in both train and test."""
    return (
        df.make + "|" + df.model + "|" + df.year.astype(str) + "|" + df.mileage.astype(int).astype(str) + "|" + df.hp.astype(int).astype(str)
    )


def build() -> pd.DataFrame:
    log: list[tuple[str, int]] = []
    df = clean(load_raw(), log)
    df.to_parquet(PROCESSED, index=False)
    for step, n in log:
        print(f"{n:>7,}  {step}")
    return df


if __name__ == "__main__":
    build()
