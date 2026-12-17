# Dynamic Machine Data Management & Local Risk Prediction

A small web application to configure machine fields dynamically, manage machine records,
and predict a machine's risk level (Low / Medium / High) with a local Python ML model.

![Risk prediction](docs/prediction.png)

## Technologies

| Part | Technology |
|------|------------|
| Backend | Python 3.10+, FastAPI |
| Database | SQLite (built into Python, no server to install) |
| ML component | Python, scikit-learn (RandomForestClassifier), pandas, FastAPI |
| Frontend | Plain HTML, CSS and JavaScript (no build step), served by the backend |
| Tests | pytest |

No cloud or external AI services are used. The model is trained locally on synthetic data.

## Project structure

```
backend/
  app/main.py        REST API: fields, machines, prediction; serves the frontend
  app/db.py          SQLite connection + seeding of the default fields
  app/schemas.py     Request models and validation of dynamic machine data
  app/ml_client.py   HTTP client for the ML service
  schema.sql         Database setup (applied automatically on startup)
  tests/             API tests
ml_service/
  train.py           Generates synthetic data, trains and saves the model
  service.py         Local ML REST service (/predict, /model-info)
  model/             Trained model (risk_model.joblib) + metadata.json
  tests/             ML service tests
frontend/
  index.html, app.js, styles.css
run.sh               Starts everything (macOS / Linux)
```

## Setup and run

Requirements: Python 3.10 or newer.

### Option A: one command (macOS / Linux)

```bash
./run.sh
```

Then open http://localhost:8000.

### Option B: step by step (any OS, including Windows)

1. Create a virtual environment and install dependencies (from the project root):

   ```bash
   python -m venv .venv
   ```

   Activate it: `source .venv/bin/activate` on macOS/Linux, or `.venv\Scripts\activate` on Windows.

   ```bash
   pip install -r backend/requirements.txt -r ml_service/requirements.txt
   ```

2. **Start the Python ML component** (terminal 1):

   ```bash
   cd ml_service
   python train.py
   uvicorn service:app --port 8001
   ```

   `python train.py` is optional because a trained model is already included in `ml_service/model/`.
   Running it regenerates the synthetic data and retrains the model.

3. **Start the backend and web UI** (terminal 2, with the virtual environment active):

   ```bash
   cd backend
   uvicorn app.main:app --port 8000
   ```

4. Open http://localhost:8000.

The SQLite database file (`backend/machines.db`) is created automatically on first start
and seeded with the default fields (Machine Name, Temperature, Pressure, Vibration).
Interactive API docs: http://localhost:8000/docs (backend) and http://localhost:8001/docs (ML service).

### Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `ML_SERVICE_URL` | `http://127.0.0.1:8001` | Where the backend finds the ML service |
| `DB_PATH` | `backend/machines.db` | SQLite database file |

### Running the tests

```bash
cd backend && python -m pytest -q
cd ml_service && python -m pytest -q
```

## Architecture

```
┌──────────────┐  REST/JSON   ┌───────────────────────┐   REST/JSON   ┌─────────────────────┐
│   Web UI     │ ───────────▶ │  Backend (FastAPI)    │ ────────────▶ │  ML service (FastAPI)│
│ HTML/JS      │ ◀─────────── │  :8000                │ ◀──────────── │  :8001              │
└──────────────┘              │  validation, CRUD     │               │  scikit-learn model  │
                              └──────────┬────────────┘               └─────────────────────┘
                                         │ SQL
                                  ┌──────▼──────┐
                                  │   SQLite    │  fields · machines (JSON) · predictions
                                  └─────────────┘
```

Prediction flow (`POST /api/machines/{id}/predict`):

1. The **Web UI** sends the selected machine's id to the backend.
2. The **backend** loads the machine's data from the **database**.
3. The backend sends the values to the **Python ML service** (`POST /predict`) over a local REST call.
4. The ML service picks the features the model was trained on, predicts, and returns the
   **risk level**, the class probabilities, and which features it used or ignored.
5. The backend stores the result in the `predictions` table and returns it to the **Web UI**.

I chose a separate ML service over calling Python in-process because it keeps the ML part independent:
it can be retrained, versioned and scaled without touching the backend. Communication is plain HTTP/JSON.

### Main API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET / POST | `/api/fields` | List / add field definitions |
| PUT / DELETE | `/api/fields/{id}` | Edit (name, required, options) / delete a field |
| GET / POST | `/api/machines` | List / create machine records |
| GET / PUT / DELETE | `/api/machines/{id}` | View / edit / delete a machine |
| POST | `/api/machines/{id}/predict` | Run the risk prediction for a machine |
| GET | `/api/model-info` | Features and version of the current ML model |

## Dynamic fields

Fields are **data, not code**. The database has two main tables:

- `fields`: one row per field definition (`key`, `label`, `type` = text/number/dropdown,
  `required`, `options` as a JSON array, `position`).
- `machines`: one row per machine, with all of its values in a single JSON column `data`,
  for example `{"machine_name": "Press A", "temperature": 85, "pressure": 120, "vibration": "High"}`.

Adding a field inserts a **row** into `fields`; it never adds a column. So no schema change or
migration is needed for new fields. The backend validates each submission against the *current*
field configuration (required, number, allowed dropdown option). The UI builds the machine form
and the table columns from `GET /api/fields`, so nothing about specific fields is hardcoded
outside of the initial seed data.

Design decisions:

- Each field gets a stable `key` generated from its name (`"Humidity"` → `humidity`). The key is
  used for storage and for matching fields to model features. The display name can be renamed later
  without breaking stored data or the model mapping.
- A field's **type cannot be changed** after creation, so existing values stay valid.
- **Deleting a field** removes its values from every machine's JSON, so no orphaned data remains.
- If a new **required** field is added, existing machines are not broken. They must provide a value
  the next time they are edited.

I chose a JSON column over an Entity-Attribute-Value table (`machine_id, field_id, value`) because it
is simpler to read and write whole records, and SQLite and PostgreSQL both support querying JSON.
EAV would be a reasonable alternative if per-field indexing or reporting across many fields mattered more.

## Dynamic field challenge: the Humidity scenario

![Field configuration](docs/fields.png)

**How the application handles the new field.**
The user adds *Humidity (Number)* in *Field Configuration*. It is stored as a new row in `fields`.
It immediately appears in the machine form and table, is validated as a number, and its values are
saved in each machine's JSON data. No code change, restart or database migration is needed.

**Can the existing ML model use it? No.**
The model was trained on exactly three features: temperature, pressure and vibration. A trained
model cannot use an input it never saw during training. The backend still sends all non-text values,
including humidity. The ML service compares them with the feature list saved in `model/metadata.json`
and uses only the trained features. It does not reject the request; it reports humidity under
`ignored_features`. The UI shows this clearly ("Stored but not used by model v1.0.0: humidity"), and the
*Used by ML model* column on the field configuration page shows which fields the model uses.
Predictions keep working exactly as before. If a feature the model *needs* is missing, the service
returns a clear validation error instead of guessing.

**What would be required for the model to use Humidity in the future:**

1. **Collect data.** Record humidity for enough machines, together with real risk outcomes (labels).
   Old records without humidity need a strategy: exclude them, or fill in values (e.g. median).
2. **Retrain.** Add `humidity` to the feature list in `train.py` and train a new model on the new data.
3. **Evaluate.** Compare the new model with the current one on a held-out test set and only switch
   if it is better.
4. **Version and deploy.** Save it as a new version (e.g. `2.0.0`) with an updated `metadata.json`.
   Because the service reads its expected features from the metadata, and the backend already sends
   all field values by key, **no backend or frontend change is needed**. The new model picks up
   `humidity` automatically.
5. **Handle missing values.** With humidity optional, the new model (or the service) needs a rule for
   machines without a value, such as imputation or a clear "missing input" error.

Possible later improvements: a "Retrain model" button that trains on the stored records, keeping old
model versions to roll back to, and letting the user map a field to a model feature explicitly
instead of matching by key.

## The ML model

- **Data:** 3,000 synthetic rows (`train.py`). The risk label comes from a weighted score of
  temperature, pressure and vibration plus random noise.
- **Model:** a scikit-learn `Pipeline` with an ordinal encoder for vibration and a `RandomForestClassifier`.
- **Accuracy:** about 87% on the held-out synthetic test set. The goal is to demonstrate the flow,
  not accuracy.
- **Example:** Temperature 85, Pressure 120, Vibration High → **Risk Level: High**.

## Screenshots

| Machine records | Field configuration |
|---|---|
| ![Machines](docs/machines.png) | ![Fields](docs/fields.png) |

## Notes

- Not production-ready by design: no authentication, SQLite only, and a single model version.
- No passwords, API keys or tokens are used or committed.
