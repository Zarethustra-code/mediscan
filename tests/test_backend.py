"""Backend factory: correct adapter selection, and the removed Google stub is gone."""
import pytest

from model_backend import HuggingFaceBackend, OllamaBackend, get_backend


def test_ollama_is_default(monkeypatch):
    monkeypatch.delenv("MEDISCAN_BACKEND", raising=False)
    assert isinstance(get_backend(), OllamaBackend)


def test_select_ollama_and_hf():
    assert isinstance(get_backend("ollama"), OllamaBackend)
    assert isinstance(get_backend("hf"), HuggingFaceBackend)


def test_google_backend_removed():
    # The unfinished Gemini stub was removed — asking for it is now an error.
    with pytest.raises(ValueError):
        get_backend("google")


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_backend("does-not-exist")


def test_ollama_default_model_id():
    b = get_backend("ollama")
    assert "gemma" in b.model_id.lower()
