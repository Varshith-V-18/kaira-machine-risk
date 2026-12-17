import pytest
from fastapi.testclient import TestClient

from app import main, ml_client


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    with TestClient(main.app) as c:
        yield c


VALID = {"machine_name": "Press 1", "temperature": 85, "pressure": 120, "vibration": "High"}


def test_default_fields_are_seeded(client):
    keys = [f["key"] for f in client.get("/api/fields").json()]
    assert keys == ["machine_name", "temperature", "pressure", "vibration"]


def test_machine_crud(client):
    created = client.post("/api/machines", json={"data": VALID})
    assert created.status_code == 201
    mid = created.json()["id"]

    assert client.get(f"/api/machines/{mid}").json()["data"]["temperature"] == 85

    updated = client.put(f"/api/machines/{mid}", json={"data": {**VALID, "temperature": "90.5"}})
    assert updated.json()["data"]["temperature"] == 90.5

    assert client.delete(f"/api/machines/{mid}").status_code == 204
    assert client.get(f"/api/machines/{mid}").status_code == 404


def test_validation_errors(client):
    r = client.post("/api/machines", json={"data": {"temperature": "hot", "vibration": "Extreme"}})
    assert r.status_code == 422
    errors = r.json()["detail"]["errors"]
    assert "Machine Name is required" in errors
    assert "Temperature must be a number" in errors
    assert any(e.startswith("Vibration must be one of") for e in errors)


def test_add_humidity_field_without_schema_change(client):
    r = client.post("/api/fields", json={"label": "Humidity", "type": "number", "required": False})
    assert r.status_code == 201
    assert r.json()["key"] == "humidity"

    m = client.post("/api/machines", json={"data": {**VALID, "humidity": 60}}).json()
    assert m["data"]["humidity"] == 60

    # Duplicate names are rejected
    assert client.post("/api/fields", json={"label": "humidity", "type": "number"}).status_code == 409


def test_dropdown_needs_options(client):
    r = client.post("/api/fields", json={"label": "Status", "type": "dropdown", "options": []})
    assert r.status_code == 422


def test_delete_field_removes_values(client):
    field = client.post("/api/fields", json={"label": "Humidity", "type": "number"}).json()
    mid = client.post("/api/machines", json={"data": {**VALID, "humidity": 60}}).json()["id"]
    client.delete(f"/api/fields/{field['id']}")
    assert "humidity" not in client.get(f"/api/machines/{mid}").json()["data"]


def test_predict_sends_data_to_ml_and_stores_result(client, monkeypatch):
    sent = {}

    def fake_predict(features):
        sent.update(features)
        return {
            "risk_level": "High",
            "probabilities": {"Low": 0.0, "Medium": 0.1, "High": 0.9},
            "model_version": "1.0.0",
            "used_features": ["temperature", "pressure", "vibration"],
            "ignored_features": ["humidity"],
        }

    monkeypatch.setattr(ml_client, "predict", fake_predict)
    client.post("/api/fields", json={"label": "Humidity", "type": "number"})
    mid = client.post("/api/machines", json={"data": {**VALID, "humidity": 60}}).json()["id"]

    r = client.post(f"/api/machines/{mid}/predict")
    assert r.status_code == 200
    assert r.json()["risk_level"] == "High"
    assert "machine_name" not in sent  # free text is not sent to the model
    assert sent["humidity"] == 60
    assert client.get(f"/api/machines/{mid}").json()["latest_prediction"]["risk_level"] == "High"


def test_predict_when_ml_service_is_down(client, monkeypatch):
    monkeypatch.setenv("ML_SERVICE_URL", "http://127.0.0.1:9")
    mid = client.post("/api/machines", json={"data": VALID}).json()["id"]
    r = client.post(f"/api/machines/{mid}/predict")
    assert r.status_code == 503
