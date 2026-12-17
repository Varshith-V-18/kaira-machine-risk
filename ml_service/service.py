"""Local ML prediction service (FastAPI).

Run:  uvicorn service:app --port 8001
Endpoints:
  GET  /health      -> service status
  GET  /model-info  -> the features the model expects (from metadata.json)
  POST /predict     -> {"features": {...}} -> risk level
"""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_DIR = Path(__file__).parent / "model"

_model = None
_metadata: dict[str, Any] = {}


def load_model() -> None:
    global _model, _metadata
    model_path = MODEL_DIR / "risk_model.joblib"
    if not model_path.exists():
        raise RuntimeError("Model not found. Run `python train.py` first.")
    _model = joblib.load(model_path)
    _metadata = json.loads((MODEL_DIR / "metadata.json").read_text())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Machine Risk ML Service", lifespan=lifespan)


class PredictRequest(BaseModel):
    # Any machine data, keyed by field key. Extra fields (e.g. humidity) are allowed.
    features: dict[str, Any]


class PredictResponse(BaseModel):
    risk_level: str
    probabilities: dict[str, float]
    model_version: str
    used_features: list[str]
    ignored_features: list[str]


def prepare_input(features: dict[str, Any]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Pick out the features the model knows, validate them, and report the rest."""
    expected = _metadata["features"]
    expected_names = [f["name"] for f in expected]
    row: dict[str, Any] = {}
    errors: list[str] = []

    for feat in expected:
        name = feat["name"]
        value = features.get(name)
        if value is None or value == "":
            errors.append(f"'{name}' is missing")
            continue
        if feat["type"] == "number":
            try:
                row[name] = float(value)
            except (TypeError, ValueError):
                errors.append(f"'{name}' must be a number")
        else:
            if value not in feat["categories"]:
                errors.append(f"'{name}' must be one of {feat['categories']}")
            row[name] = value

    if errors:
        raise HTTPException(status_code=422, detail={"message": "Invalid model input", "errors": errors})

    ignored = sorted(k for k in features if k not in expected_names)
    return pd.DataFrame([row], columns=expected_names), expected_names, ignored


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    return _metadata


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    X, used, ignored = prepare_input(req.features)
    proba = _model.predict_proba(X)[0]
    classes = list(_model.classes_)
    probabilities = {label: round(float(proba[classes.index(label)]), 3) for label in _metadata["labels"]}
    risk = max(probabilities, key=probabilities.get)
    return PredictResponse(
        risk_level=risk,
        probabilities=probabilities,
        model_version=_metadata["version"],
        used_features=used,
        ignored_features=ignored,
    )
