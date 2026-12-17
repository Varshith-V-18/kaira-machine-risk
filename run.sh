#!/usr/bin/env bash
# Starts the ML service (port 8001) and the backend + web UI (port 8000).
# Usage: ./run.sh      then open http://localhost:8000
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -r backend/requirements.txt -r ml_service/requirements.txt

if [ ! -f ml_service/model/risk_model.joblib ]; then
  (cd ml_service && python train.py)
fi

(cd ml_service && uvicorn service:app --port 8001) &
ML_PID=$!
trap 'kill $ML_PID 2>/dev/null' EXIT

echo "Open http://localhost:8000"
cd backend && uvicorn app.main:app --port 8000
