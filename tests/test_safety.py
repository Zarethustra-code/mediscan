"""Emergency detection: red-flag questions must be caught deterministically and get
an emergency message instead of a model-generated answer."""
import pytest

import safety


@pytest.mark.parametrize("text", [
    "I have severe chest pain",
    "he can't breathe",
    "she is unconscious on the floor",
    "I think I took an overdose",
    "took too many pills",
    "my throat is closing up",
    "he is having a seizure",
    "I want to kill myself",
    "coughing up blood",
])
def test_emergencies_detected(text):
    assert safety.looks_like_emergency(text) is True
    assert safety.emergency_response(text, "English") is not None


@pytest.mark.parametrize("text", [
    "can I take this with food?",
    "what does this antibiotic do?",
    "how many days should I take it?",
    "is it okay to take at night?",
    "",
])
def test_normal_questions_not_flagged(text):
    assert safety.looks_like_emergency(text) is False
    assert safety.emergency_response(text, "English") is None


def test_partial_word_does_not_falsely_trigger():
    # 'overdose' substring must match phrase boundaries, not fire on unrelated words.
    assert safety.looks_like_emergency("the dose is 500mg") is False
    assert safety.looks_like_emergency("I take one dose in the morning") is False


def test_response_language_selection():
    en = safety.emergency_response("chest pain", "English")
    yo = safety.emergency_response("chest pain", "Yoruba")
    assert en != yo
    assert "emergency" in en.lower()


def test_unknown_language_defaults_to_english():
    r = safety.emergency_response("chest pain", "Klingon")
    assert "emergency" in r.lower()


def test_yoruba_phrase_detected():
    assert safety.looks_like_emergency("o daku patapata") is True  # fainted
