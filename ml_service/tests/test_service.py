from fastapi.testclient import TestClient

from service import app


def client() -> TestClient:
    return TestClient(app)


def test_high_risk_example():
    with client() as c:
        r = c.post("/predict", json={"features": {"temperature": 110, "pressure": 170, "vibration": "High"}})
        assert r.status_code == 200
        assert r.json()["risk_level"] == "High"


def test_low_risk_example():
    with client() as c:
        r = c.post("/predict", json={"features": {"temperature": 35, "pressure": 60, "vibration": "Low"}})
        assert r.json()["risk_level"] == "Low"


def test_extra_field_is_ignored_not_rejected():
    with client() as c:
        r = c.post(
            "/predict",
            json={"features": {"temperature": 85, "pressure": 120, "vibration": "High", "humidity": 60}},
        )
        assert r.status_code == 200
        assert r.json()["ignored_features"] == ["humidity"]


def test_missing_feature_returns_422():
    with client() as c:
        r = c.post("/predict", json={"features": {"temperature": 85, "vibration": "High"}})
        assert r.status_code == 422
        assert "'pressure' is missing" in r.json()["detail"]["errors"]
