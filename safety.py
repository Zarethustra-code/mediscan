"""
safety.py — deterministic safety gate for MediScan's free-text Q&A.

Some questions must NEVER be left to a language model to answer. If a user types
something that reads like a medical emergency ("chest pain", "he's unconscious",
"took too many pills"), MediScan should not generate a chatty reply — it should
immediately tell them to get real, urgent help.

This gate runs in PYTHON, before any model call, so the response is consistent and
can't be softened, hallucinated, or lost in a `reasoning` channel. Detection is
keyword/phrase based (matched on diacritic-folded text so a few Yorùbá phrases work
too); the safe message is returned in the user's selected language.

Public API:
    emergency_response(question, language) -> str | None
        A ready-to-show emergency message if the text trips a red-flag phrase,
        else None (let the normal Q&A path handle it).
    looks_like_emergency(text) -> bool
"""
from __future__ import annotations

import re
import unicodedata

# Red-flag phrases. Matched as whole words/phrases on folded (lowercased,
# diacritic-stripped) text. English terms are the primary, reliable signal — they
# often appear even when the UI language is Yorùbá — plus a few common Yorùbá phrases.
_EMERGENCY_PHRASES = (
    # cardiac / breathing
    "chest pain", "chest tightness", "tightness in my chest", "pain in my chest",
    "can't breathe", "cant breathe", "cannot breathe", "can t breathe",
    "difficulty breathing", "trouble breathing", "short of breath",
    "shortness of breath", "struggling to breathe", "not breathing",
    "stopped breathing", "gasping",
    # overdose / poisoning
    "overdose", "over dose", "overdosed", "took too many", "too many pills",
    "took too much", "poisoned", "poisoning",
    # collapse / consciousness
    "unconscious", "passed out", "collapsed", "unresponsive", "won't wake up",
    "wont wake up", "not waking up", "fainted",
    # allergic reaction
    "severe allergic reaction", "anaphylaxis", "anaphylactic",
    "throat closing", "throat is closing", "swollen throat", "face swelling",
    "swelling of the face", "lips swelling",
    # stroke / bleeding / self-harm
    "stroke", "face drooping", "slurred speech",
    "heavy bleeding", "bleeding heavily", "won't stop bleeding",
    "wont stop bleeding", "coughing up blood", "vomiting blood",
    "seizure", "convulsion", "convulsing",
    "suicide", "kill myself", "end my life", "want to die",
    # common Yorùbá red-flags (best-effort)
    "irora aya", "aya n dun",          # chest pain / chest hurts
    "ko le mi", "emi kukuru",          # can't breathe / short breath
    "daku", "ko ji",                   # fainted / won't wake
    "oogun apoju",                     # overdose (too much medicine)
    "eje n jade",                      # bleeding
)

_EMERGENCY_EN = (
    "⚠️ This sounds like it could be a medical emergency. MediScan cannot help "
    "with emergencies.\n\n"
    "Please call your local emergency number or go to the nearest emergency "
    "department right now. If someone is unconscious, not breathing, having a "
    "severe allergic reaction, or bleeding heavily, get emergency help "
    "immediately — do not wait."
)

_EMERGENCY_YO = (
    "⚠️ Èyí dàbí pàjáwìrì ìṣègùn. MediScan kò lè ràn ọ́ lọ́wọ́ nínú pàjáwìrì.\n\n"
    "Jọ̀wọ́ pe nọ́mbà pàjáwìrì ní agbègbè rẹ tàbí lọ sí ilé-ìwòsàn tí ó sún mọ́ ọ "
    "báyìí. Bí ẹnìkan kò bá jí, kò lè mí, ó ní ìfúnpá líle, tàbí ẹ̀jẹ̀ ń jáde púpọ̀, "
    "wá ìrànlọ́wọ́ pàjáwìrì lẹ́sẹ̀kẹsẹ̀ — má ṣe dúró."
)

_EMERGENCY_BY_LANG = {"English": _EMERGENCY_EN, "Yoruba": _EMERGENCY_YO}


def _fold(text: str) -> str:
    """Lowercase + strip diacritics so 'àyà' folds to 'aya', 'can't' stays 'can t'."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    # collapse apostrophes/punctuation to spaces so "can't" == "can t" == "cant"
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


# Pre-fold the phrase table once at import.
_FOLDED_PHRASES = tuple(_fold(p) for p in _EMERGENCY_PHRASES)


def looks_like_emergency(text: str) -> bool:
    """True if `text` contains a red-flag emergency phrase."""
    folded = _fold(text or "")
    if not folded:
        return False
    padded = f" {folded} "
    return any(f" {p} " in padded for p in _FOLDED_PHRASES if p)


def emergency_response(question: str, language: str = "English") -> str | None:
    """Return a localized emergency message if `question` looks urgent, else None."""
    if looks_like_emergency(question):
        return _EMERGENCY_BY_LANG.get(language, _EMERGENCY_EN)
    return None


__all__ = ["looks_like_emergency", "emergency_response"]
