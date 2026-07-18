"""schema.validate_result: coerce arbitrary model output into the safe contract."""
from schema import MediScanResult, validate_result


def test_extra_keys_dropped():
    r = validate_result({"items": [], "plain_summary": "x", "hacker": "rm -rf"})
    assert "hacker" not in r
    assert r["_ok"] is True


def test_missing_fields_default_empty():
    r = validate_result({})
    assert r["items"] == [] and r["warnings"] == [] and r["reminders"] == []
    assert r["plain_summary"] == ""


def test_warnings_scalar_becomes_list():
    r = validate_result({"warnings": "single warning"})
    assert r["warnings"] == ["single warning"]


def test_item_missing_keys_filled():
    r = validate_result({"items": [{"name": "X"}]})
    it = r["items"][0]
    assert it["name"] == "X"
    assert it["dosage"] == "" and it["instructions"] == "" and it["purpose"] == ""


def test_control_chars_stripped():
    r = validate_result({"plain_summary": "line1\x00\x07line2"})
    assert "\x00" not in r["plain_summary"] and "\x07" not in r["plain_summary"]


def test_long_strings_are_capped():
    r = validate_result({"plain_summary": "a" * 10000})
    assert len(r["plain_summary"]) <= 2000


def test_too_many_items_capped():
    r = validate_result({"items": [{"name": f"m{i}"} for i in range(200)]})
    assert len(r["items"]) <= 40


def test_non_dict_input_degrades_safely():
    for bad in (None, "text", 42, ["a", "b"]):
        r = validate_result(bad)
        assert r["_ok"] is False
        assert r["items"] == []


def test_numeric_fields_coerced_to_string():
    r = validate_result({"items": [{"name": 500, "dosage": 12.5}]})
    assert r["items"][0]["name"] == "500"
    assert r["items"][0]["dosage"] == "12.5"


def test_pydantic_model_is_strict_typed():
    m = MediScanResult.model_validate({"items": [{"name": "A"}], "warnings": ["w"]})
    assert isinstance(m.items[0].name, str)
    assert m.warnings == ["w"]
