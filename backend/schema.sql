-- Database schema (SQLite). Applied automatically on backend startup.
--
-- Key design: machine values are stored as a JSON document, and the list of
-- fields lives in its own table. Adding a field (e.g. Humidity) is a new ROW
-- in `fields`, never a new COLUMN, so no schema change is needed.

CREATE TABLE IF NOT EXISTS fields (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    key         TEXT    NOT NULL UNIQUE,          -- stable identifier, e.g. "humidity"
    label       TEXT    NOT NULL,                 -- display name, e.g. "Humidity"
    type        TEXT    NOT NULL CHECK (type IN ('text', 'number', 'dropdown')),
    required    INTEGER NOT NULL DEFAULT 0,       -- 0 = optional, 1 = required
    options     TEXT    NOT NULL DEFAULT '[]',    -- JSON array, used by dropdowns
    position    INTEGER NOT NULL DEFAULT 0,       -- display order
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS machines (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    data        TEXT    NOT NULL DEFAULT '{}',    -- JSON: {"machine_name": "...", "temperature": 85, ...}
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    machine_id        INTEGER NOT NULL REFERENCES machines(id) ON DELETE CASCADE,
    risk_level        TEXT    NOT NULL,
    probabilities     TEXT    NOT NULL,           -- JSON
    model_version     TEXT    NOT NULL,
    used_features     TEXT    NOT NULL,           -- JSON array
    ignored_features  TEXT    NOT NULL,           -- JSON array
    created_at        TEXT    NOT NULL DEFAULT (datetime('now'))
);
