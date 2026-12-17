"""SQLite connection helpers and initial seed data."""
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

BACKEND_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = BACKEND_DIR / "schema.sql"

# The default fields from the assessment. They are only *seed data*: after the
# first start they live in the database and can be changed from the UI.
DEFAULT_FIELDS = [
    {"key": "machine_name", "label": "Machine Name", "type": "text", "required": True, "options": []},
    {"key": "temperature", "label": "Temperature", "type": "number", "required": True, "options": []},
    {"key": "pressure", "label": "Pressure", "type": "number", "required": True, "options": []},
    {"key": "vibration", "label": "Vibration", "type": "dropdown", "required": True,
     "options": ["Low", "Medium", "High"]},
]


def db_path() -> str:
    return os.environ.get("DB_PATH", str(BACKEND_DIR / "machines.db"))


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA_PATH.read_text())
        if conn.execute("SELECT COUNT(*) FROM fields").fetchone()[0] == 0:
            for pos, f in enumerate(DEFAULT_FIELDS):
                conn.execute(
                    "INSERT INTO fields (key, label, type, required, options, position) VALUES (?, ?, ?, ?, ?, ?)",
                    (f["key"], f["label"], f["type"], int(f["required"]), json.dumps(f["options"]), pos),
                )
