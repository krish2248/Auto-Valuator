"""FastAPI service: POST /predict, GET /health.   uvicorn api.main:app --port 7860"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from autoval.model import Valuator

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "valuator.joblib"
val: Valuator = joblib.load(MODEL_PATH)

app = FastAPI(title="Auto-Valuator", version="1.0.0", description="Fair-price ranges for used cars in Germany (2021 AutoScout24 listing prices).")
app.add_middleware(CORSMiddleware, allow_origins=["https://krish2248.github.io", "http://localhost:4173"], allow_methods=["GET", "POST"], allow_headers=["*"])


class Car(BaseModel):
    make: str
    model: str
    year: int = Field(ge=2011, le=2021)
    mileage: float = Field(ge=0, le=500_000)
    hp: float = Field(ge=40, le=700)
    fuel: Literal["Petrol", "Diesel", "Hybrid", "Electric", "Gas (LPG/CNG)"]
    gear: Literal["Manual", "Automatic"]
    offer: Literal["Used", "Pre-registered", "Demonstration", "Employee's car"] = "Used"


class Valuation(BaseModel):
    low: float
    likely: float
    high: float
    base: float
    contributions: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Valuation)
def predict(car: Car) -> Valuation:
    cats = val.encoder.categories
    if car.make not in cats["make"]:
        raise HTTPException(422, f"Unknown make '{car.make}'")
    if car.model not in cats["model"]:
        raise HTTPException(422, f"Unknown model '{car.model}' — rare models are grouped as '<make> (other)'")
    d = car.model_dump()
    p = val.predict([d]).iloc[0]
    base, phi = val.shapley(d)
    return Valuation(low=float(p.low), likely=float(p.likely), high=float(p.high), base=base, contributions=phi)
