"""Shared pytest fixtures for MediScan.

Everything here runs WITHOUT a model, a network, or espeak-ng: the backend is
faked, so the whole app pipeline (parse -> validate -> render -> PDF/TXT) is
tested deterministically and offline.
"""
import io
import os
import sys

import pytest
from PIL import Image

# Make the project root importable when pytest is run from anywhere.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SAMPLE_IMAGE = os.path.join(ROOT, "samples", "sample_prescription.png")

# A realistic, valid model reply used across pipeline tests.
GOOD_JSON = """{
  "items": [
    {"name": "Amoxicillin", "dosage": "500 mg", "instructions": "Take 1 capsule three times a day for 7 days", "purpose": "A common antibiotic"},
    {"name": "Vitamin D", "dosage": "1000 IU", "instructions": "Take one tablet in the morning", "purpose": "Bone health"},
    {"name": "Haemoglobin", "dosage": "8.4 g/dL (ref 13.0-17.0)", "instructions": "This value is LOW", "purpose": "Measures haemoglobin in the blood"}
  ],
  "warnings": ["One lab value is outside the normal range; discuss it with a doctor", "Always confirm with a pharmacist"],
  "plain_summary": "This prescription has two medicines and one blood test result that is lower than normal.",
  "reminders": ["Amoxicillin: 1 capsule 3x/day for 7 days"]
}"""


class FakeBackend:
    """Stand-in ModelBackend: returns a canned reply (or raises) — no model needed."""

    model_id = "fake/gemma-test"

    def __init__(self, reply=GOOD_JSON, exc=None):
        self._reply = reply
        self._exc = exc
        self.calls = []

    def generate(self, image, system_prompt, user_instruction):
        self.calls.append((system_prompt, user_instruction))
        if self._exc is not None:
            raise self._exc
        return self._reply


@pytest.fixture
def sample_image_path():
    assert os.path.exists(SAMPLE_IMAGE), "sample_prescription.png is required for tests"
    return SAMPLE_IMAGE


@pytest.fixture
def sample_pil(sample_image_path):
    return Image.open(sample_image_path).convert("RGB")


@pytest.fixture
def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def use_fake_backend(monkeypatch):
    """Patch app._cached_backend to return a FakeBackend of our choosing."""
    import app

    def _install(reply=GOOD_JSON, exc=None):
        backend = FakeBackend(reply=reply, exc=exc)
        monkeypatch.setattr(app, "_cached_backend", lambda name: backend)
        return backend

    return _install
