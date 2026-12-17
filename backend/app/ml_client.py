"""HTTP client for the local Python ML service."""
import os
from typing import Any

import httpx


class MLServiceError(Exception):
    def __init__(self, status_code: int, detail: Any):
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


def ml_url() -> str:
    return os.environ.get("ML_SERVICE_URL", "http://127.0.0.1:8001")


def _call(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    try:
        resp = httpx.request(method, f"{ml_url()}{path}", timeout=10, **kwargs)
    except httpx.HTTPError:
        raise MLServiceError(503, "ML service is not reachable. Is it running on " + ml_url() + "?")
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise MLServiceError(resp.status_code, detail)
    return resp.json()


def predict(features: dict[str, Any]) -> dict[str, Any]:
    return _call("POST", "/predict", json={"features": features})


def model_info() -> dict[str, Any]:
    return _call("GET", "/model-info")
