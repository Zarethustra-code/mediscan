"""PDF + plain-text export: real files are produced, with unique names, from a
validated result — and malformed input degrades to None instead of crashing."""
import os

from app import _PLAN_DISCLAIMER, save_pdf, save_txt
from schema import validate_result

RESULT = validate_result({
    "items": [
        {"name": "Amoxicillin", "dosage": "500 mg", "instructions": "twice a day"},
        {"name": "Vitamin D", "dosage": "1000 IU", "instructions": "one in the morning"},
    ],
    "warnings": ["Confirm with a pharmacist"],
    "plain_summary": "Two medicines. Yorùbá test: ẹ̀jẹ̀ ọmọ.",
    "reminders": ["Finish the full course"],
})


def test_pdf_is_generated_and_valid():
    path = save_pdf(RESULT, "English")
    assert path and os.path.exists(path)
    with open(path, "rb") as fh:
        assert fh.read(5) == b"%PDF-"
    assert path.endswith(".pdf")


def test_pdf_filenames_are_unique():
    p1 = save_pdf(RESULT, "English")
    p2 = save_pdf(RESULT, "English")
    assert p1 != p2  # unique names, no overwrite (privacy)


def test_txt_is_generated_with_content_and_disclaimer():
    path = save_txt(RESULT)
    assert path and os.path.exists(path)
    text = open(path, encoding="utf-8").read()
    assert "Amoxicillin" in text
    assert "Vitamin D" in text
    # unscheduled meds + the organisation-only disclaimer both appear
    assert _PLAN_DISCLAIMER in text
    assert "Time not specified" in text


def test_txt_preserves_unicode():
    path = save_txt(RESULT)
    text = open(path, encoding="utf-8").read()
    assert "ẹ̀jẹ̀" in text


def test_save_with_empty_result_returns_none():
    assert save_pdf(None, "English") is None
    assert save_txt(None) is None
    assert save_pdf({}, "English") is None


def test_pdf_survives_weird_content():
    weird = validate_result({
        "items": [{"name": "X" * 500, "instructions": "y" * 500}],
        "plain_summary": "z" * 1000,
    })
    path = save_pdf(weird, "English")
    assert path and os.path.exists(path)
