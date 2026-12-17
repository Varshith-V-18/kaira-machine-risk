"""Train the machine risk model on synthetic data.

Run:  python train.py
Creates: model/risk_model.joblib and model/metadata.json

The model is intentionally simple. The goal is to demonstrate the full flow
(UI -> backend -> ML -> UI), not to be highly accurate.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

MODEL_DIR = Path(__file__).parent / "model"
MODEL_VERSION = "1.0.0"

# The features this model was trained on. The backend uses the *field key*
# (e.g. "temperature") to match machine data to these features.
NUMERIC_FEATURES = ["temperature", "pressure"]
CATEGORICAL_FEATURES = {"vibration": ["Low", "Medium", "High"]}
LABELS = ["Low", "Medium", "High"]


def generate_data(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic machine readings with a rule-based risk label + noise."""
    rng = np.random.default_rng(seed)
    temperature = rng.uniform(30, 120, n)   # degrees C
    pressure = rng.uniform(50, 180, n)      # PSI
    vibration = rng.choice(["Low", "Medium", "High"], n, p=[0.45, 0.35, 0.20])

    vib_score = pd.Series(vibration).map({"Low": 0.0, "Medium": 1.0, "High": 2.0}).to_numpy()
    # Normalised risk score: hotter, higher pressure, stronger vibration = riskier
    score = (
        (temperature - 30) / 90 * 1.2
        + (pressure - 50) / 130 * 1.0
        + vib_score * 0.6
        + rng.normal(0, 0.15, n)  # noise so the problem is not perfectly separable
    )
    label = np.where(score < 1.1, "Low", np.where(score < 1.9, "Medium", "High"))

    return pd.DataFrame(
        {"temperature": temperature, "pressure": pressure, "vibration": vibration, "risk": label}
    )


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(categories=list(CATEGORICAL_FEATURES.values())),
                list(CATEGORICAL_FEATURES.keys()),
            ),
        ]
    )
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def main() -> None:
    df = generate_data()
    X = df[NUMERIC_FEATURES + list(CATEGORICAL_FEATURES.keys())]
    y = df["risk"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, pipeline.predict(X_test))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "risk_model.joblib")

    # Metadata travels with the model so the service knows which inputs it needs.
    metadata = {
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "RandomForestClassifier",
        "features": (
            [{"name": f, "type": "number"} for f in NUMERIC_FEATURES]
            + [{"name": f, "type": "category", "categories": c} for f, c in CATEGORICAL_FEATURES.items()]
        ),
        "labels": LABELS,
        "test_accuracy": round(float(accuracy), 3),
        "training_rows": len(X_train),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Model saved to {MODEL_DIR} (test accuracy: {accuracy:.3f})")


if __name__ == "__main__":
    main()
