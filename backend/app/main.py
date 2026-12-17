"""Backend API (FastAPI).

Run (from the backend folder):  uvicorn app.main:app --port 8000
Also serves the frontend at http://localhost:8000
"""
import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import ml_client
from .db import get_conn, init_db
from .schemas import FieldCreate, FieldUpdate, MachineIn, make_key, validate_machine_data

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Machine Data Management API", lifespan=lifespan)


# ---------- helpers ----------

def field_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "key": row["key"],
        "label": row["label"],
        "type": row["type"],
        "required": bool(row["required"]),
        "options": json.loads(row["options"]),
        "position": row["position"],
    }


def load_fields(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM fields ORDER BY position, id").fetchall()
    return [field_row(r) for r in rows]


def prediction_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "risk_level": row["risk_level"],
        "probabilities": json.loads(row["probabilities"]),
        "model_version": row["model_version"],
        "used_features": json.loads(row["used_features"]),
        "ignored_features": json.loads(row["ignored_features"]),
        "created_at": row["created_at"],
    }


def machine_row(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    latest = conn.execute(
        "SELECT * FROM predictions WHERE machine_id = ? ORDER BY id DESC LIMIT 1", (row["id"],)
    ).fetchone()
    return {
        "id": row["id"],
        "data": json.loads(row["data"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "latest_prediction": prediction_row(latest),
    }


def get_machine_or_404(conn: sqlite3.Connection, machine_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM machines WHERE id = ?", (machine_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Machine not found")
    return row


def check_dropdown_options(field_type: str, options: list[str]) -> None:
    if field_type == "dropdown" and not options:
        raise HTTPException(422, "A dropdown field needs at least one option")


# ---------- field configuration ----------

@app.get("/api/fields")
def list_fields() -> list[dict[str, Any]]:
    with get_conn() as conn:
        return load_fields(conn)


@app.post("/api/fields", status_code=201)
def create_field(body: FieldCreate) -> dict[str, Any]:
    check_dropdown_options(body.type, body.options)
    key = make_key(body.label)
    options = body.options if body.type == "dropdown" else []
    with get_conn() as conn:
        if conn.execute("SELECT 1 FROM fields WHERE key = ?", (key,)).fetchone():
            raise HTTPException(409, f"A field named '{body.label}' already exists")
        position = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM fields").fetchone()[0]
        cur = conn.execute(
            "INSERT INTO fields (key, label, type, required, options, position) VALUES (?, ?, ?, ?, ?, ?)",
            (key, body.label, body.type, int(body.required), json.dumps(options), position),
        )
        return field_row(conn.execute("SELECT * FROM fields WHERE id = ?", (cur.lastrowid,)).fetchone())


@app.put("/api/fields/{field_id}")
def update_field(field_id: int, body: FieldUpdate) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM fields WHERE id = ?", (field_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Field not found")
        current = field_row(row)
        label = body.label.strip() if body.label else current["label"]
        required = current["required"] if body.required is None else body.required
        options = current["options"] if body.options is None else body.options
        if current["type"] != "dropdown":
            options = []
        check_dropdown_options(current["type"], options)
        conn.execute(
            "UPDATE fields SET label = ?, required = ?, options = ? WHERE id = ?",
            (label, int(required), json.dumps(options), field_id),
        )
        return field_row(conn.execute("SELECT * FROM fields WHERE id = ?", (field_id,)).fetchone())


@app.delete("/api/fields/{field_id}", status_code=204)
def delete_field(field_id: int) -> None:
    with get_conn() as conn:
        row = conn.execute("SELECT key FROM fields WHERE id = ?", (field_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Field not found")
        conn.execute("DELETE FROM fields WHERE id = ?", (field_id,))
        # Remove the value from every machine's JSON so no orphaned data is left behind.
        conn.execute("UPDATE machines SET data = json_remove(data, '$.' || ?)", (row["key"],))


# ---------- machine records ----------

@app.get("/api/machines")
def list_machines() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM machines ORDER BY id").fetchall()
        return [machine_row(conn, r) for r in rows]


@app.get("/api/machines/{machine_id}")
def get_machine(machine_id: int) -> dict[str, Any]:
    with get_conn() as conn:
        return machine_row(conn, get_machine_or_404(conn, machine_id))


@app.post("/api/machines", status_code=201)
def create_machine(body: MachineIn) -> dict[str, Any]:
    with get_conn() as conn:
        data, errors = validate_machine_data(load_fields(conn), body.data)
        if errors:
            raise HTTPException(422, {"message": "Validation failed", "errors": errors})
        cur = conn.execute("INSERT INTO machines (data) VALUES (?)", (json.dumps(data),))
        return machine_row(conn, get_machine_or_404(conn, cur.lastrowid))


@app.put("/api/machines/{machine_id}")
def update_machine(machine_id: int, body: MachineIn) -> dict[str, Any]:
    with get_conn() as conn:
        get_machine_or_404(conn, machine_id)
        data, errors = validate_machine_data(load_fields(conn), body.data)
        if errors:
            raise HTTPException(422, {"message": "Validation failed", "errors": errors})
        conn.execute(
            "UPDATE machines SET data = ?, updated_at = datetime('now') WHERE id = ?",
            (json.dumps(data), machine_id),
        )
        return machine_row(conn, get_machine_or_404(conn, machine_id))


@app.delete("/api/machines/{machine_id}", status_code=204)
def delete_machine(machine_id: int) -> None:
    with get_conn() as conn:
        get_machine_or_404(conn, machine_id)
        conn.execute("DELETE FROM machines WHERE id = ?", (machine_id,))


# ---------- risk prediction ----------

@app.get("/api/model-info")
def get_model_info() -> dict[str, Any]:
    try:
        return ml_client.model_info()
    except ml_client.MLServiceError as e:
        raise HTTPException(e.status_code, e.detail)


@app.post("/api/machines/{machine_id}/predict")
def predict_risk(machine_id: int) -> dict[str, Any]:
    """Web UI -> Backend -> Database -> Python ML service -> Database -> Web UI."""
    with get_conn() as conn:
        row = get_machine_or_404(conn, machine_id)
        data = json.loads(row["data"])
        # Send every value except free text; the ML service picks the features it knows.
        text_keys = {f["key"] for f in load_fields(conn) if f["type"] == "text"}
        features = {k: v for k, v in data.items() if k not in text_keys}

    try:
        result = ml_client.predict(features)
    except ml_client.MLServiceError as e:
        raise HTTPException(e.status_code, e.detail)

    with get_conn() as conn:
        conn.execute(
            """INSERT INTO predictions
               (machine_id, risk_level, probabilities, model_version, used_features, ignored_features)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                machine_id,
                result["risk_level"],
                json.dumps(result["probabilities"]),
                result["model_version"],
                json.dumps(result["used_features"]),
                json.dumps(result["ignored_features"]),
            ),
        )
        latest = conn.execute(
            "SELECT * FROM predictions WHERE machine_id = ? ORDER BY id DESC LIMIT 1", (machine_id,)
        ).fetchone()
        return {"machine_id": machine_id, **prediction_row(latest)}


# ---------- frontend ----------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
