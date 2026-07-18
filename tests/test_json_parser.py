"""parse_json_safely: it must recover structured data from messy model output and
NEVER raise, whatever the model returns."""
from model_backend import parse_json_safely


def test_clean_json():
    r = parse_json_safely('{"items":[{"name":"Aspirin","dosage":"75mg"}],'
                          '"warnings":["w"],"plain_summary":"hi","reminders":["r"]}')
    assert r["_ok"] is True
    assert r["items"][0]["name"] == "Aspirin"
    assert r["plain_summary"] == "hi"


def test_fenced_json_block():
    text = 'Sure!\n```json\n{"items":[],"plain_summary":"ok"}\n```\nthanks'
    r = parse_json_safely(text)
    assert r["_ok"] is True
    assert r["plain_summary"] == "ok"


def test_trailing_commas_are_repaired():
    text = '{"items":[{"name":"B",}],"warnings":[],"plain_summary":"s",}'
    r = parse_json_safely(text)
    assert r["_ok"] is True
    assert r["items"][0]["name"] == "B"


def test_json_embedded_in_prose():
    text = 'Here is the result: {"items":[],"plain_summary":"embedded"} — hope it helps.'
    r = parse_json_safely(text)
    assert r["_ok"] is True
    assert r["plain_summary"] == "embedded"


def test_item_as_bare_string_is_wrapped():
    r = parse_json_safely('{"items":["Amoxicillin 500mg"],"plain_summary":""}')
    assert r["items"][0]["name"] == "Amoxicillin 500mg"


def test_non_json_falls_back_to_summary():
    r = parse_json_safely("I could not read this image clearly.")
    assert r["_ok"] is False
    assert "could not read" in r["plain_summary"]
    assert r["items"] == []


def test_empty_and_none_never_raise():
    for bad in ("", "   ", None):
        r = parse_json_safely(bad)
        assert r["_ok"] is False
        assert r["items"] == [] and r["warnings"] == [] and r["reminders"] == []


def test_broken_json_never_raises():
    for bad in ('{"items":[', '{not json at all', '{"items": {"nested": "wrong"}}', "```"):
        r = parse_json_safely(bad)  # must not raise
        assert isinstance(r, dict)
        assert set(("items", "warnings", "plain_summary", "reminders")).issubset(r)


def test_always_has_contract_keys():
    r = parse_json_safely('{"unexpected":"shape"}')
    for key in ("items", "warnings", "plain_summary", "reminders", "_ok", "_raw"):
        assert key in r
