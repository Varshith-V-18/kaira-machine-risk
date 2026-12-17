"""Request/response models and validation of dynamic machine data."""
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

FieldType = Literal["text", "number", "dropdown"]


def _clean_options(options: list[str]) -> list[str]:
    cleaned: list[str] = []
    for opt in options:
        opt = opt.strip()
        if opt and opt not in cleaned:
            cleaned.append(opt)
    return cleaned


class FieldCreate(BaseModel):
    label: str = Field(min_length=1, max_length=50)
    type: FieldType
    required: bool = False
    options: list[str] = []

    @field_validator("label")
    @classmethod
    def strip_label(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Field name cannot be empty")
        return v

    @field_validator("options")
    @classmethod
    def clean_options(cls, v: list[str]) -> list[str]:
        return _clean_options(v)


class FieldUpdate(BaseModel):
    # The key and type are fixed after creation so existing data stays valid.
    label: Optional[str] = Field(default=None, min_length=1, max_length=50)
    required: Optional[bool] = None
    options: Optional[list[str]] = None

    @field_validator("options")
    @classmethod
    def clean_options(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        return None if v is None else _clean_options(v)


class MachineIn(BaseModel):
    data: dict[str, Any]


def make_key(label: str) -> str:
    """'Humidity (%)' -> 'humidity'. Keys are what the ML model matches on."""
    key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return key or "field"


def validate_machine_data(fields: list[dict], data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate submitted values against the *current* field configuration.

    Returns (cleaned_data, errors). Unknown keys are dropped.
    """
    cleaned: dict[str, Any] = {}
    errors: list[str] = []

    for f in fields:
        raw = data.get(f["key"])
        empty = raw is None or (isinstance(raw, str) and raw.strip() == "")
        if empty:
            if f["required"]:
                errors.append(f"{f['label']} is required")
            continue

        if f["type"] == "number":
            try:
                num = float(raw)
            except (TypeError, ValueError):
                errors.append(f"{f['label']} must be a number")
                continue
            cleaned[f["key"]] = int(num) if num.is_integer() else num
        elif f["type"] == "dropdown":
            if raw not in f["options"]:
                errors.append(f"{f['label']} must be one of: {', '.join(f['options'])}")
                continue
            cleaned[f["key"]] = raw
        else:
            cleaned[f["key"]] = str(raw).strip()

    return cleaned, errors
