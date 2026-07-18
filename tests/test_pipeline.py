"""End-to-end app pipeline with a faked backend: analyze() and ask() must produce
rendered cards and correct state, and degrade gracefully on every failure path."""
import pytest

import app

# Index map of analyze()'s return tuple (kept in sync with _ANALYZE_OUT in app.py).
SUMMARY, AUDIO, AUDIO_NOTE, MEDS, PLAN, WARN, QA, ASK_GRP, SAVE_GRP, \
    STATE_RESULT, STATE_IMAGE, STATE_QA = range(12)


@pytest.fixture(autouse=True)
def _mute_tts(monkeypatch):
    # Keep the pipeline hermetic: never shell out to espeak-ng during tests.
    monkeypatch.setattr(app.tts, "synthesize", lambda *a, **k: None)


def test_analyze_happy_path(sample_pil, use_fake_backend):
    use_fake_backend()
    out = app.analyze(sample_pil, "English", "ollama")
    assert len(out) == 12
    assert "Amoxicillin" in out[MEDS]
    assert "lower than normal" in out[SUMMARY]
    # lab value excluded from the plan, med with explicit morning slotted
    assert "Vitamin D" in out[PLAN]
    # state carries the validated result
    assert out[STATE_RESULT]["_ok"] is True
    assert out[STATE_RESULT]["items"][0]["name"] == "Amoxicillin"


def test_analyze_missing_image_shows_error():
    out = app.analyze(None, "English", "ollama")
    assert "No image" in out[SUMMARY] or "image" in out[SUMMARY].lower()
    assert out[STATE_RESULT] is None


def test_analyze_backend_error_is_caught(sample_pil, use_fake_backend):
    from model_backend import BackendError
    use_fake_backend(exc=BackendError("ollama down"))
    out = app.analyze(sample_pil, "English", "ollama")
    assert "error" in out[SUMMARY].lower()
    assert out[STATE_RESULT] is None


def test_analyze_unexpected_error_is_caught(sample_pil, use_fake_backend):
    use_fake_backend(exc=ValueError("boom"))
    out = app.analyze(sample_pil, "English", "ollama")
    assert "error" in out[SUMMARY].lower()


def test_analyze_empty_model_reply(sample_pil, use_fake_backend):
    use_fake_backend(reply="")
    out = app.analyze(sample_pil, "English", "ollama")
    # no crash; summary card still renders and state marks it not-ok
    assert out[STATE_RESULT]["_ok"] is False


def test_ask_emergency_shortcircuits_model(sample_pil, use_fake_backend):
    backend = use_fake_backend()
    result = {"items": [], "plain_summary": "x", "warnings": [], "reminders": []}
    html, history, cleared = app.ask("I have severe chest pain", result, sample_pil,
                                     "English", "ollama", [])
    assert cleared == ""
    assert len(history) == 1
    assert "emergency" in history[0][1].lower()
    # the model was NOT called for an emergency
    assert backend.calls == []


def test_ask_normal_question_calls_model(sample_pil, use_fake_backend):
    backend = use_fake_backend(reply="Take it after food. Confirm with your pharmacist.")
    result = {"items": [], "plain_summary": "x", "warnings": [], "reminders": []}
    html, history, _ = app.ask("Can I take it with food?", result, sample_pil,
                               "English", "ollama", [])
    assert len(history) == 1
    assert "pharmacist" in history[0][1].lower()
    assert len(backend.calls) == 1


def test_ask_without_result_is_noop(sample_pil, use_fake_backend):
    use_fake_backend()
    html, history, _ = app.ask("hello", None, sample_pil, "English", "ollama", [])
    assert history == []
