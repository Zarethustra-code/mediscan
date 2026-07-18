"""
tts.py — OFFLINE text-to-speech for MediScan.

After MediScan explains a prescription/lab report, the user can press play and HEAR
the plain-language summary read aloud, in the SAME language they selected. This stays
fully offline — the whole point of the app is local, no-internet use.

Engine choice (researched on this Linux box, 2026-07-15):
  * English -> espeak-ng (system package). Genuinely offline, robotic but clear.
               VERIFIED working here (22 kHz mono WAV).
  * Yoruba  -> NO offline voice is available on this machine, so we FALL BACK
               gracefully (return None; the UI shows a short note, never crashes):
        - espeak-ng 1.52 ships NO Yoruba (`yo`) voice — it has af/am/sw, not yo/ig/ha.
        - Piper has NO Yoruba voice in rhasspy/piper-voices (langs jump sw -> te),
          and Python 3.14 has no onnxruntime wheel yet, so Piper won't even load here.

We deliberately do NOT use any cloud TTS (gTTS / ElevenLabs / etc.) — that would break
the offline story.

SYSTEM DEPENDENCY (install once — do NOT auto-run sudo, tell the user):
    sudo apt install espeak-ng

Public API:
    synthesize(text, language) -> path to a .wav, or None if unavailable here.
    is_available(language)     -> bool
    unavailable_reason(language) -> short user-facing string ("" if it IS available)

synthesize() NEVER raises into the UI: any failure is logged and returns None, so a
TTS problem can never block the text results from rendering.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from typing import Optional

log = logging.getLogger("mediscan.tts")

# MediScan's two UI languages -> the espeak-ng voice we try for each.
# A None (or missing) value means "no offline voice on this engine" -> graceful
# fallback. Overridable by env so a future voice can be wired without code changes,
# e.g. MEDISCAN_TTS_YO_VOICE=yo once an espeak-ng with Yoruba is installed.
_LANG_VOICE = {
    "English": os.getenv("MEDISCAN_TTS_EN_VOICE", "en-us"),
    "Yoruba": os.getenv("MEDISCAN_TTS_YO_VOICE"),  # unset -> None -> graceful fallback
}

# Words-per-minute: a little slower than espeak's 175 default, for listeners with low
# literacy or poor eyesight (the reason this feature exists).
_SPEED_WPM = int(os.getenv("MEDISCAN_TTS_WPM", "150"))

# Generated WAVs live here (small; Gradio serves them to the browser).
_OUT_DIR = os.path.join(tempfile.gettempdir(), "mediscan_tts")


@lru_cache(maxsize=1)
def _espeak_bin() -> Optional[str]:
    """Resolve the espeak-ng binary once. MEDISCAN_ESPEAK_BIN overrides PATH lookup."""
    return os.getenv("MEDISCAN_ESPEAK_BIN") or shutil.which("espeak-ng")


@lru_cache(maxsize=1)
def _available_voice_codes() -> frozenset:
    """Voice codes espeak-ng reports on this machine (parsed once, then cached)."""
    binary = _espeak_bin()
    if not binary:
        return frozenset()
    try:
        out = subprocess.run(
            [binary, "--voices"], capture_output=True, text=True, timeout=15
        ).stdout
    except Exception as exc:  # binary missing / broken / timeout
        log.warning("espeak-ng --voices failed: %s", exc)
        return frozenset()
    codes = set()
    for line in out.splitlines()[1:]:  # skip the header row
        parts = line.split()
        if len(parts) >= 2:
            codes.add(parts[1].lower())  # column 2 = voice code (e.g. "en-us")
    return frozenset(codes)


def voice_for(language: str) -> Optional[str]:
    """The espeak-ng voice code to use for `language`, or None if none is available."""
    want = _LANG_VOICE.get(language)
    if not want:
        return None
    codes = _available_voice_codes()
    if want.lower() in codes:
        return want
    base = want.split("-")[0].lower()  # 'en-us' requested but only 'en' present
    if base in codes:
        return base
    return None


def is_available(language: str) -> bool:
    """True if we can synthesize offline audio for `language` on this machine."""
    return _espeak_bin() is not None and voice_for(language) is not None


def unavailable_reason(language: str) -> str:
    """A short, user-facing reason audio is off, or '' when it IS available."""
    if _espeak_bin() is None:
        return ("Audio needs the espeak-ng system package "
                "(install once: sudo apt install espeak-ng).")
    if voice_for(language) is None:
        return f"{language} speech isn't available offline on this machine."
    return ""


def synthesize(text: str, language: str) -> Optional[str]:
    """
    Render `text` to a .wav spoken in `language`, fully offline.

    Returns the path to the generated file, or None if TTS is unavailable for that
    language on this machine. Never raises — failures are logged and become None.
    """
    text = (text or "").strip()
    if not text:
        return None

    binary = _espeak_bin()
    if not binary:
        log.info("TTS off: espeak-ng not found (install: sudo apt install espeak-ng).")
        return None

    voice = voice_for(language)
    if not voice:
        log.info("TTS off: no offline %s voice on this machine.", language)
        return None

    try:
        os.makedirs(_OUT_DIR, exist_ok=True)
        _prune_old(_OUT_DIR)  # privacy: don't let spoken summaries pile up on disk
        fd, path = tempfile.mkstemp(
            prefix=f"summary_{language.lower()}_", suffix=".wav", dir=_OUT_DIR
        )
        os.close(fd)
        # Text goes in on STDIN (not argv) so quotes / dashes / newlines in the
        # summary can't be mis-read as options or break the shell.
        proc = subprocess.run(
            [binary, "-v", voice, "-s", str(_SPEED_WPM), "-w", path],
            input=text, capture_output=True, text=True, timeout=60,
        )
        if proc.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) == 0:
            log.warning("espeak-ng failed (rc=%s): %s",
                        proc.returncode, (proc.stderr or "").strip()[:200])
            _safe_unlink(path)
            return None
        return path
    except Exception as exc:  # never propagate into the UI
        log.warning("TTS synthesis error: %s", exc)
        return None


def _safe_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _prune_old(directory: str, max_age_s: int = 3600) -> None:
    """Best-effort delete of WAVs older than max_age_s. Never raises."""
    import time
    try:
        now = time.time()
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            try:
                if os.path.isfile(path) and now - os.path.getmtime(path) > max_age_s:
                    os.unlink(path)
            except OSError:
                pass
    except OSError:
        pass


if __name__ == "__main__":
    # Manual smoke test:
    #   python tts.py "Take one tablet twice a day" English
    import sys

    logging.basicConfig(level=logging.INFO)
    txt = sys.argv[1] if len(sys.argv) > 1 else "Take one tablet twice a day after food."
    lang = sys.argv[2] if len(sys.argv) > 2 else "English"
    print(f"espeak-ng: {_espeak_bin()}")
    print(f"available voices (sample): {sorted(list(_available_voice_codes()))[:8]} ...")
    print(f"is_available({lang!r}) = {is_available(lang)}")
    out = synthesize(txt, lang)
    print(f"synthesize -> {out}")
    if not out:
        print(f"reason: {unavailable_reason(lang)}")
