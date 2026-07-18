"""Prompt formatting + language selection (translation control)."""
import app
from prompts import DISCLAIMER, LANGUAGES, system_prompt, user_instruction


def test_languages_are_the_two_supported():
    assert LANGUAGES == ["English", "Yoruba"]


def test_system_prompt_sets_output_language():
    assert "OUTPUT LANGUAGE: English" in system_prompt("English")
    assert "OUTPUT LANGUAGE: Yoruba" in system_prompt("Yoruba")


def test_unknown_language_falls_back_to_english():
    p = system_prompt("Klingon")
    assert "OUTPUT LANGUAGE: English" in p
    assert "Klingon" not in p


def test_prompt_keeps_json_contract_keys():
    p = system_prompt("English")
    for key in ("items", "warnings", "plain_summary", "reminders"):
        assert key in p


def test_prompt_forbids_diagnosing_and_dose_changes():
    p = system_prompt("English").lower()
    assert "not a doctor" in p
    assert "diagnose" in p
    # strengthened safety wording added for the hackathon build
    assert "dose" in p


def test_user_instruction_mentions_language():
    assert "Yoruba" in user_instruction("Yoruba")
    assert "English" in user_instruction("English")


def test_qa_prompt_has_safety_guardrails():
    p = app._qa_system_prompt("English").lower()
    assert "not a doctor" in p
    assert "pharmacist" in p


def test_disclaimer_is_non_empty_and_warns():
    assert "not a substitute" in DISCLAIMER.lower()
