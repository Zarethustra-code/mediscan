"""
schema.py — validation layer for the model's JSON output (pydantic v2).

The model is asked to return STRICT JSON with the shape
    {items:[{name,dosage,instructions,purpose}], warnings:[], plain_summary:"", reminders:[]}
but a small local model will sometimes return a string where a list was expected,
omit fields, add extra keys, or emit control characters. This module coerces any
such output into a clean, type-safe structure so the UI can render it without ever
trusting raw LLM text.

Design:
  * `validate_result()` NEVER raises — a malformed payload degrades to an empty,
    validated result with `_ok=False`, and the caller decides how to surface it.
  * Everything is length-capped and control-char stripped, so a runaway generation
    can't blow up the renderer or the PDF writer.
  * The public return value stays a plain ``dict`` (with the same keys the app has
    always used) so nothing downstream needs to change.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Guardrails against pathological generations (repetition loops, giant blobs).
_MAX_STR = 2000        # per free-text field
_MAX_NAME = 200        # per medication / lab-test name
_MAX_ITEMS = 40        # medications + lab tests
_MAX_LIST = 30         # warnings / reminders entries

# Keys the app understands for a structured item.
ITEM_KEYS = ("name", "dosage", "instructions", "purpose")


def _clean_str(value: Any, limit: int = _MAX_STR) -> str:
    """Flatten any scalar/list to a single trimmed line of printable text.

    Strips ASCII/Unicode control characters (except tab/newline) so neither the
    HTML renderer nor fpdf2 can be handed a control byte, and caps the length.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(_clean_str(v, limit) for v in value)
    elif isinstance(value, bool):
        value = "yes" if value else "no"
    text = str(value)
    text = "".join(
        ch for ch in text
        if ch in "\t\n" or (ord(ch) >= 32 and ord(ch) != 0x7F)
    )
    return text.strip()[:limit]


class Item(BaseModel):
    """One medication or lab test. Extra keys from the model are ignored."""

    model_config = ConfigDict(extra="ignore")

    name: str = ""
    dosage: str = ""
    instructions: str = ""
    purpose: str = ""

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, v: Any) -> str:
        return _clean_str(v, _MAX_NAME)

    @field_validator("dosage", "instructions", "purpose", mode="before")
    @classmethod
    def _clean_text(cls, v: Any) -> str:
        return _clean_str(v)


class MediScanResult(BaseModel):
    """The validated contract the UI renders. Missing/extra fields are tolerated."""

    model_config = ConfigDict(extra="ignore")

    items: list[Item] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    plain_summary: str = ""
    reminders: list[str] = Field(default_factory=list)

    @field_validator("plain_summary", mode="before")
    @classmethod
    def _clean_summary(cls, v: Any) -> str:
        return _clean_str(v)

    @field_validator("warnings", "reminders", mode="before")
    @classmethod
    def _clean_list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        raw = v if isinstance(v, (list, tuple)) else [v]
        out = []
        for entry in raw:
            text = _clean_str(entry)
            if text:
                out.append(text)
            if len(out) >= _MAX_LIST:
                break
        return out


def _pre_normalise(obj: dict) -> dict:
    """Reshape a raw model dict so it survives pydantic validation.

    The one thing pydantic can't coerce on its own is an ``items`` entry that is a
    bare string (e.g. ``"Amoxicillin 500mg"``) instead of an object — we wrap those
    as ``{"name": ...}`` so no valid line is silently dropped.
    """
    items_in = obj.get("items")
    if items_in is None:
        items_in = []
    elif not isinstance(items_in, (list, tuple)):
        items_in = [items_in]

    items: list[dict] = []
    for entry in items_in:
        if isinstance(entry, dict):
            items.append({k: entry.get(k) for k in ITEM_KEYS})
        elif entry not in (None, ""):
            items.append({"name": _clean_str(entry, _MAX_NAME)})
        if len(items) >= _MAX_ITEMS:
            break

    return {
        "items": items,
        "warnings": obj.get("warnings"),
        "plain_summary": obj.get("plain_summary"),
        "reminders": obj.get("reminders"),
    }


def _empty(raw: str, ok: bool) -> dict:
    return {"items": [], "warnings": [], "plain_summary": "",
            "reminders": [], "_ok": ok, "_raw": raw}


def validate_result(obj: Any, raw: str = "", ok: bool = True) -> dict:
    """Validate/normalise arbitrary model output into the safe UI contract.

    Returns a plain dict with keys ``items, warnings, plain_summary, reminders``
    plus ``_ok`` (did we get clean, structured data?) and ``_raw`` (original text).
    Never raises.
    """
    if not isinstance(obj, dict):
        return _empty(raw, ok=False)
    try:
        model = MediScanResult.model_validate(_pre_normalise(obj))
    except ValidationError:
        return _empty(raw, ok=False)

    result = model.model_dump()
    # Drop items that ended up with no name AND no dosage (pure noise).
    result["items"] = [
        it for it in result["items"]
        if it.get("name") or it.get("dosage") or it.get("instructions")
    ]
    result["_ok"] = ok
    result["_raw"] = raw
    return result


__all__ = ["Item", "MediScanResult", "validate_result", "ITEM_KEYS"]
