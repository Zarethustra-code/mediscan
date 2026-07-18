"""
MediScan — Gradio UI (clean light theme, Inter font, single column).

Upload a prescription/lab photo -> Gemma 4 (Ollama/HF backend) returns STRICT
JSON -> parse safely -> validate (schema.py) -> render as calm light cards. Plus three
features layered on top
of the SAME model call path (nothing in the JSON contract, backends, tts.py or
prompts.py changes):
  1. 💬 Ask about this prescription — free-text follow-up Q&A in the chosen language.
  2. 📅 Daily plan — a Morning/Afternoon/Night schedule derived IN PYTHON from the meds.
  3. 📄 Save as PDF / Share — offline one-page PDF (fpdf2 + bundled Inter) + text share.

Fonts: Inter is bundled locally under ./fonts and served by Gradio via allowed_paths
(no Google Fonts / CDN — fully offline).

Run:  python app.py            (defaults to the Ollama backend — see DEFAULT_BACKEND)
      MEDISCAN_BACKEND=hf python app.py
"""
import html
import os
import re
import tempfile
import unicodedata
from datetime import date

import gradio as gr

import safety
import tts
from model_backend import BackendError, get_backend, parse_json_safely
from prompts import DISCLAIMER, LANGUAGES, system_prompt, user_instruction

DEFAULT_BACKEND = os.getenv("MEDISCAN_BACKEND", "ollama")
BACKENDS = ["ollama", "hf"]

_BACKEND_CACHE: dict = {}


def _cached_backend(name: str):
    if name not in _BACKEND_CACHE:
        _BACKEND_CACHE[name] = get_backend(name)
    return _BACKEND_CACHE[name]


# --------------------------------------------------------------------------- #
# Paths: bundled Inter fonts + a dir for generated PDF/TXT downloads.          #
# --------------------------------------------------------------------------- #
APP_DIR = os.path.dirname(os.path.abspath(__file__))
FONTS_DIR = os.path.join(APP_DIR, "fonts")
_INTER_REGULAR = os.path.join(FONTS_DIR, "Inter-Regular.ttf")
_INTER_BOLD = os.path.join(FONTS_DIR, "Inter-Bold.ttf")
_OUT_DIR = os.path.join(tempfile.gettempdir(), "mediscan_out")
os.makedirs(_OUT_DIR, exist_ok=True)

# Privacy: generated PDFs/TXTs contain the patient's document, so they get UNIQUE
# filenames (no overwrite races, no guessable URLs) and old ones are pruned on each
# save so nothing lingers on disk longer than necessary.
_MAX_FILE_AGE_S = int(os.getenv("MEDISCAN_FILE_TTL", "3600"))  # 1 hour


def _prune_old(directory: str, max_age_s: int = _MAX_FILE_AGE_S) -> None:
    """Delete files in `directory` older than max_age_s. Best-effort, never raises."""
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


def _new_out_path(suffix: str) -> str:
    """A fresh, unique path under _OUT_DIR (also prunes stale files first)."""
    _prune_old(_OUT_DIR)
    fd, path = tempfile.mkstemp(prefix="mediscan-", suffix=suffix, dir=_OUT_DIR)
    os.close(fd)
    return path


# --------------------------------------------------------------------------- #
# Light theme + Inter. Gradio serves the .ttf at /gradio_api/file=<abs> when   #
# the fonts dir is in allowed_paths (verified). @font-face points there — no   #
# CDN, fully offline. Colors are finalized in the CSS; the theme handles the   #
# coarse strokes and pins light values (base + _dark twins) so it stays light. #
# --------------------------------------------------------------------------- #
PAGE, CARD, PANEL = "#eef1ef", "#ffffff", "#f8faf9"
INK, INK2, INK3 = "#182420", "#5c6b64", "#8a978f"
ACCENT, ACCENT_SOFT = "#129e73", "#e7f5ef"
BORDER = "#e2e8e4"
WARN_BG, WARN_BORDER, WARN_HEAD = "#fff6ec", "#f4dcc0", "#b45309"

_SANS = ["Inter", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto",
         "Noto Sans", "Liberation Sans", "system-ui", "sans-serif"]
_MONO = ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"]


def _font_face(weight: int, fname: str) -> str:
    url = f"/gradio_api/file={os.path.join(FONTS_DIR, fname)}"
    return ("@font-face{font-family:'Inter';font-style:normal;font-display:swap;"
            f"font-weight:{weight};src:url('{url}') format('truetype');}}")


FONT_CSS = (
    _font_face(400, "Inter-Regular.ttf")
    + _font_face(600, "Inter-SemiBold.ttf")
    + _font_face(700, "Inter-Bold.ttf")
)

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.gray,
    radius_size=gr.themes.sizes.radius_lg,
    font=_SANS, font_mono=_MONO,
).set(
    body_background_fill=PAGE, body_background_fill_dark=PAGE,
    background_fill_primary=CARD, background_fill_primary_dark=CARD,
    background_fill_secondary=PANEL, background_fill_secondary_dark=PANEL,
    block_background_fill=CARD, block_background_fill_dark=CARD,
    block_border_width="1px", block_border_color=BORDER, block_border_color_dark=BORDER,
    border_color_primary=BORDER, border_color_primary_dark=BORDER,
    block_radius="16px",
    body_text_color=INK, body_text_color_dark=INK,
    body_text_color_subdued=INK2, body_text_color_subdued_dark=INK2,
    block_label_text_color=INK2, block_label_text_color_dark=INK2,
    block_label_background_fill=CARD, block_label_background_fill_dark=CARD,
    color_accent=ACCENT,
    button_primary_background_fill=ACCENT, button_primary_background_fill_dark=ACCENT,
    button_primary_background_fill_hover="#0e885f", button_primary_background_fill_hover_dark="#0e885f",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_primary_border_color=ACCENT, button_primary_border_color_dark=ACCENT,
    input_background_fill=CARD, input_background_fill_dark=CARD,
    input_border_color=BORDER, input_border_color_dark=BORDER,
    input_border_color_focus=ACCENT, input_border_color_focus_dark=ACCENT,
)

# Light is the ONLY theme: set ?__theme=light before the app bundle reads it (no reload).
FORCE_LIGHT_HEAD = """
<script>
(function () {
  var u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    history.replaceState(null, '', u.toString());
  }
})();
</script>
"""

CSS = FONT_CSS + """
:root, .light, .gradio-container{
  color-scheme: light;
  --pg:#eef1ef; --card:#ffffff; --panel:#f8faf9; --ink:#182420; --ink2:#5c6b64; --ink3:#8a978f;
  --accent:#129e73; --accent-d:#0e885f; --accent-soft:#e7f5ef; --border:#e2e8e4;
  --warn-bg:#fff6ec; --warn-br:#f4dcc0; --warn-head:#b45309; --warn-ink:#7c4a12;
  --font:'Inter',-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans","Liberation Sans",system-ui,sans-serif;
}
.gradio-container, body, gradio-app{ background:var(--pg) !important; color:var(--ink) !important;
  font-family:var(--font) !important; }
/* single, centered, mobile-friendly column */
.gradio-container{ max-width:680px !important; margin:0 auto !important; padding:8px 14px 40px !important; }
.gradio-container .prose, .gradio-container p, .gradio-container li,
.gradio-container span, .gradio-container label{ color:var(--ink); font-family:var(--font); }
footer{ display:none !important; }
:where(button,a,input,select,textarea,[tabindex]):focus-visible{
  outline:none; box-shadow:0 0 0 3px var(--accent-soft), 0 0 0 4px var(--accent); }

/* header (centered) */
#ms-header{ text-align:center; padding:14px 0 2px; }
#ms-header .ms-title{ font-size:30px; font-weight:700; letter-spacing:-.02em; color:var(--ink); }
#ms-header .ms-tag{ color:var(--ink2); font-size:15.5px; margin-top:2px; }
#ms-header .ms-badge{ display:inline-flex; align-items:center; gap:7px; margin-top:12px;
  background:var(--accent-soft); border:1px solid #cfeadd; color:#0c7a58;
  font-size:12.5px; font-weight:600; padding:6px 13px; border-radius:999px; }
#ms-header .ms-badge .dot{ width:7px; height:7px; border-radius:999px; background:var(--accent); }

/* the input panel + all cards */
#ms-input-panel{ background:var(--card); border:1px solid var(--border); border-radius:20px;
  padding:18px !important; box-shadow:0 1px 3px rgba(24,36,32,.05); margin-top:12px; }
#ms-input-panel .block, #ms-input-panel .form{ background:transparent !important; border:none !important; }
#ms-input-panel label span{ color:var(--ink2) !important; font-weight:600; }
.ms-image .image-container, .ms-image [data-testid="image"]{ background:var(--panel) !important;
  border-radius:16px; min-height:210px; }

/* language segmented pill — Gradio marks the active option with a .selected class */
.ms-lang fieldset{ display:flex; gap:6px; padding:5px; background:var(--panel) !important;
  border:1px solid var(--border) !important; border-radius:999px; }
.ms-lang fieldset .wrap{ display:flex; gap:6px; width:100%; background:transparent !important;
  border:none !important; box-shadow:none !important; }
.ms-lang label{ flex:1 1 0; display:flex; justify-content:center; align-items:center;
  margin:0 !important; padding:9px 10px !important; border:none !important; border-radius:999px !important;
  font-size:14.5px; font-weight:600; color:var(--ink2) !important; background:transparent !important;
  box-shadow:none !important; cursor:pointer; }
.ms-lang label span{ color:inherit !important; }
.ms-lang label input{ display:none !important; width:0 !important; height:0 !important; }
.ms-lang label.selected{ background:var(--accent) !important; color:#fff !important;
  box-shadow:0 1px 2px rgba(18,158,115,.4); }

/* advanced accordion (backend dropdown) — small/secondary */
#ms-advanced{ background:var(--panel) !important; border:1px solid var(--border) !important;
  border-radius:14px; margin-top:12px; }
#ms-advanced .label-wrap span{ color:var(--ink2) !important; font-size:13px; font-weight:600; }
#ms-backend{ max-width:260px; }
#ms-backend label span{ font-size:12px; color:var(--ink3) !important; }
#ms-hint p{ color:var(--ink3) !important; font-size:11.5px; margin:8px 2px 0; text-align:center; }

/* primary button */
#ms-go{ width:100%; margin-top:14px; padding:15px 18px !important; border:none !important;
  border-radius:14px !important; font-size:16.5px !important; font-weight:700 !important; color:#fff !important;
  background:var(--accent) !important; box-shadow:0 6px 16px rgba(18,158,115,.24);
  transition:filter .15s ease, transform .06s ease, box-shadow .15s ease; }
#ms-go:hover{ filter:brightness(1.05); box-shadow:0 8px 20px rgba(18,158,115,.32); }
#ms-go:active{ transform:translateY(1px); }

/* result slots collapse when empty; cards provide the chrome */
.result-slot{ background:transparent !important; border:none !important; padding:0 !important; }
.result-slot:empty{ display:none; }
.ms-card{ background:var(--card); border:1px solid var(--border); border-radius:18px;
  padding:18px 20px; margin-top:14px; box-shadow:0 1px 3px rgba(24,36,32,.05); }
.ms-card__title{ font-size:16px; font-weight:700; color:var(--ink); margin:0 0 12px;
  display:flex; align-items:center; gap:9px; }
.ms-card__body p{ color:var(--ink); line-height:1.62; margin:0 0 8px; font-size:15.5px; }
.ms-card__body p:last-child{ margin-bottom:0; }
.ms-muted{ color:var(--ink3) !important; }
.ms-list{ margin:0; padding-left:20px; } .ms-list li{ margin:6px 0; line-height:1.55; color:var(--ink); }
.ms-note{ background:#fdecec; border:1px solid #f3c9c9; color:#9b2c2c; border-radius:10px;
  padding:8px 11px; font-size:13px; margin-bottom:10px; }
.ms-card--summary{ border-top:3px solid var(--accent); }

/* medicines: simple list (not a heavy table) */
.ms-med{ padding:12px 0; border-bottom:1px solid var(--border); }
.ms-med:first-child{ padding-top:0; } .ms-med:last-child{ border-bottom:none; padding-bottom:0; }
.ms-med-head{ display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }
.ms-med-name{ font-weight:700; font-size:15.5px; color:var(--ink); }
.ms-pill-dose{ background:var(--accent-soft); color:#0c7a58; font-size:12.5px; font-weight:600;
  padding:2px 10px; border-radius:999px; }
.ms-med-instr{ color:var(--ink); font-size:14.5px; margin-top:4px; line-height:1.5; }
.ms-med-purpose{ color:var(--ink3); font-size:13px; margin-top:3px; }

/* daily plan grid */
.ms-plan-grid{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
.ms-slot{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:11px 12px; }
.ms-slot-h{ font-weight:700; font-size:13px; color:var(--ink2); margin-bottom:7px; }
.ms-slot ul{ margin:0; padding-left:16px; } .ms-slot li{ font-size:13.5px; margin:3px 0; color:var(--ink); }
.ms-plan-note{ margin-top:12px; background:var(--accent-soft); border-radius:12px; padding:10px 12px;
  font-size:13.5px; color:#0c6a4d; } .ms-plan-note b{ color:#0b5c43; }
.ms-plan-rem{ margin-top:12px; } .ms-plan-rem b{ font-size:13.5px; color:var(--ink2); }
.ms-plan-rem ul{ margin:6px 0 0; padding-left:20px; } .ms-plan-rem li{ font-size:14px; margin:4px 0; }
/* "Time not specified" — the safe default when no time of day is written */
.ms-plan-unspec{ margin-top:12px; background:var(--panel); border:1px solid var(--border);
  border-radius:12px; padding:11px 13px; }
.ms-plan-h{ font-weight:700; font-size:13.5px; color:var(--ink2); }
.ms-plan-sub{ color:var(--ink3); font-size:12.5px; margin:2px 0 6px; }
.ms-plan-unspec ul{ margin:0; padding-left:20px; } .ms-plan-unspec li{ font-size:14px; margin:4px 0; }
.ms-freq{ background:var(--accent-soft); color:#0c7a58; font-size:12px; font-weight:600;
  padding:1px 8px; border-radius:999px; }
.ms-plan-disc{ margin-top:12px; padding-top:10px; border-top:1px solid var(--border);
  color:var(--ink3); font-size:12px; font-style:italic; }
@media (max-width:520px){ .ms-plan-grid{ grid-template-columns:1fr; } }

/* warnings (Please check) — warm amber */
.ms-card--warn{ background:var(--warn-bg); border:1px solid var(--warn-br); }
.ms-card--warn .ms-card__title{ color:var(--warn-head); }
.ms-card--warn .ms-list li{ color:var(--warn-ink); } .ms-card--warn .ms-list li::marker{ color:var(--warn-head); }

/* error card */
.ms-card--error{ background:#fdecec; border:1px solid #f3c9c9; }
.ms-card--error .ms-card__title{ color:#9b2c2c; } .ms-card--error .ms-card__body p{ color:#9b2c2c; }

/* empty + loading */
.ms-card--empty, .ms-card--loading{ border-style:dashed; background:var(--panel); }
.ms-loading{ display:flex; align-items:center; gap:12px; color:var(--ink2); }
.ms-spinner{ width:20px; height:20px; flex:none; border-radius:999px;
  border:3px solid var(--accent-soft); border-top-color:var(--accent); animation:ms-spin .8s linear infinite; }
@keyframes ms-spin{ to{ transform:rotate(360deg); } }
@media (prefers-reduced-motion:reduce){ *{ animation:none !important; } }

/* audio (listen chip) */
#ms-audio{ background:var(--panel) !important; border:1px solid var(--border) !important; border-radius:14px; margin-top:12px; }
#ms-audio label span{ color:var(--ink2) !important; }
#ms-note p{ color:var(--ink3) !important; font-size:12.5px; margin:6px 2px 0; }

/* ask (Q&A) */
#ms-ask-card .ms-card__title{ margin-bottom:6px; }
.ms-ask-sub{ color:var(--ink3); font-size:13px; margin:0 0 12px; }
.ms-chips{ display:flex !important; flex-wrap:wrap !important; gap:8px !important; margin-bottom:10px; }
.ms-chips > *{ flex:0 0 auto !important; width:auto !important; min-width:0 !important; }
#ms-ask-card .ms-chip{ flex:0 0 auto !important; width:auto !important; min-width:max-content !important;
  white-space:nowrap !important; background:var(--accent-soft) !important; color:#0c7a58 !important;
  border:1px solid #cfeadd !important; border-radius:999px !important; font-size:13px !important;
  font-weight:600 !important; padding:7px 14px !important; box-shadow:none !important; }
#ms-ask-btn{ background:var(--accent) !important; color:#fff !important; border:none !important;
  border-radius:12px !important; font-weight:700 !important; }
.ms-qa{ margin-top:12px; } .ms-qa+.ms-qa{ border-top:1px solid var(--border); padding-top:12px; }
.ms-qa-q{ font-weight:700; color:var(--ink); font-size:14.5px; }
.ms-qa-a{ margin-top:5px; background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:10px 13px; }
.ms-qa-a p{ font-size:14.5px; margin:0 0 6px; } .ms-qa-a p:last-child{ margin:0; }

/* save / share */
#ms-save-row{ gap:10px; margin-top:14px; }
#ms-pdf-btn, #ms-txt-btn{ border-radius:12px !important; font-weight:600 !important;
  background:var(--card) !important; color:var(--ink) !important; border:1px solid var(--border) !important; }
#ms-pdf-btn:hover, #ms-txt-btn:hover{ background:var(--panel) !important; }

/* disclaimer */
#ms-disclaimer{ margin-top:16px; }
#ms-disclaimer p{ color:var(--ink3) !important; font-size:12px; text-align:center; margin:0; }
#ms-disclaimer strong{ color:var(--ink2) !important; }
"""


# --------------------------------------------------------------------------- #
# HTML render helpers. Model text is always html.escape()d.                    #
# --------------------------------------------------------------------------- #
def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def _inline(v) -> str:
    return _esc(v).replace("\n", " ").strip()


def _as_list(v):
    if isinstance(v, (list, tuple)):
        return list(v)
    return [] if not v else [v]


def _as_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return str(v)


def _clean(v) -> str:
    """Plain, whitespace-normalised text (NOT HTML-escaped) — for the PDF/TXT and
    for the model prompt context (escaping there would corrupt the input)."""
    return _as_text(v).replace("\n", " ").strip()


def _fold(s) -> str:
    """Lowercase + strip diacritics (NFKD) so timing/frequency keyword matching works
    for both English and Yorùbá (e.g. 'ẹ̀ẹ̀mẹ́ta' -> 'eemeta')."""
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _paras(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    chunks = [c for c in text.split("\n\n") if c.strip()]
    return "".join(f"<p>{_esc(c).strip().replace(chr(10), '<br>')}</p>" for c in chunks)


def _card(title: str, body_html: str, cls: str = "") -> str:
    return (f'<div class="ms-card {cls}">'
            f'<div class="ms-card__title">{title}</div>'
            f'<div class="ms-card__body">{body_html}</div></div>')


def _format_summary(result: dict) -> str:
    summary = _as_text(result.get("plain_summary")).strip()
    note = ""
    if not result.get("_ok", True):
        note = ('<div class="ms-note">The model output wasn\'t clean JSON — showing its raw '
                "reply. Try again if this looks off.</div>")
    body = note + (_paras(summary) if summary else '<p class="ms-muted">No summary returned.</p>')
    return _card("📄 Summary", body, "ms-card--summary")


def _format_meds(items) -> str:
    rows = []
    for it in _as_list(items):
        if isinstance(it, dict):
            name = _inline(it.get("name", "")) or "—"
            dosage, instr, purpose = (_inline(it.get("dosage", "")),
                                      _inline(it.get("instructions", "")),
                                      _inline(it.get("purpose", "")))
        elif it in (None, ""):
            continue
        else:
            name, dosage, instr, purpose = _inline(it), "", "", ""
        dose = f'<span class="ms-pill-dose">{dosage}</span>' if dosage else ""
        instr = f'<div class="ms-med-instr">{instr}</div>' if instr else ""
        purpose = f'<div class="ms-med-purpose">{purpose}</div>' if purpose else ""
        rows.append(f'<div class="ms-med"><div class="ms-med-head">'
                    f'<span class="ms-med-name">{name}</span>{dose}</div>{instr}{purpose}</div>')
    body = "".join(rows) if rows else '<p class="ms-muted">No medicines detected.</p>'
    return _card("💊 Medicines", body, "ms-card--meds")


# --------------------------------------------------------------------------- #
# Feature 2 — daily plan derived IN PYTHON from the medications' frequency.    #
# --------------------------------------------------------------------------- #
# Keyword sets are matched as WHOLE WORDS (\b…\b) on diacritic-folded text, so they
# work for English AND Yorùbá and can't match inside drug names ("Diazepam", "cream").
_TIME_WORDS = {
    "morning": ("morning", "breakfast", "waking", "dawn", "sunrise",
                "aaro", "owuro", "aro"),                       # Yorùbá: àárọ̀, òwúrọ̀
    "afternoon": ("afternoon", "noon", "midday", "mid-day", "lunch",
                  "osan"),                                     # Yorùbá: ọ̀sán
    "night": ("night", "evening", "bedtime", "dinner", "before bed", "at bed", "supper",
              "before sleep", "sleep", "ale", "oru", "asale"),  # Yorùbá: alẹ́, òru, aṣalẹ́
}
_AS_NEEDED = ("as needed", "as required", "when needed", "if needed", "p.r.n", "prn",
              "as directed", "bi o ba nilo", "nigbati o nilo")   # + Yorùbá "if needed"
# Frequency (HOW OFTEN) — used only to LABEL a med, never to guess a time of day.
_FOUR = ("four times", "4 times", "qid", "q.i.d", "every 6 hours", "every six hours",
         "eemerin", "leemerin", "merin")                         # Yorùbá 4x
_THREE = ("three times", "3 times", "thrice", "tid", "t.i.d", "every 8 hours",
          "every eight hours", "eemeta", "leemeta", "meta")      # Yorùbá 3x
_TWICE = ("twice", "two times", "2 times", "bid", "b.i.d", "every 12 hours",
          "every twelve hours", "eemeji", "leemeji", "meji")     # Yorùbá 2x
_ONCE = ("once", "one time", "1 time", "once daily", "daily", "every day", "o.d", "q.d",
         "eekan", "leekan", "lojumo", "lojoojumo")               # Yorùbá once/daily

# A lab line carries "reference range", a "ref …" value, or a number next to a lab unit —
# NOT the mere word "range" (which appears in med instructions like "keep BP in range").
_LAB_RE = re.compile(
    r"reference range|\bref\b\s*[:\d]|\d\s*(?:g/dl|mg/dl|mmol/l|mmol|iu/l|x10)|x10\^", re.I)


def _has(t: str, words) -> bool:
    return any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in words)


def _looks_like_lab(it: dict) -> bool:
    return bool(_LAB_RE.search(_fold(f"{it.get('dosage', '')} {it.get('instructions', '')}")))


def _frequency_label(folded_text: str) -> str:
    """Human 'how often' label from already-folded text, or '' if unknown.
    Purely for display next to a medicine — it is NOT turned into a time of day."""
    if _has(folded_text, _FOUR):
        return "four times a day"
    if _has(folded_text, _THREE):
        return "three times a day"
    if _has(folded_text, _TWICE):
        return "twice a day"
    if _has(folded_text, _ONCE):
        return "once a day"
    return ""


def _med_timing(text: str):
    """Classify a medication's timing from its instruction/dosage text (NOT its name).

    SAFETY: a time of day is assigned ONLY when it is explicitly written (a time-of-day
    word like 'morning'/'night' or a clock time like '8am'). Frequency alone
    ('twice a day') is NEVER expanded into guessed slots — doing so could tell a patient
    to take a dose at the wrong time. Returns one of:
        ("as_needed",   None)          take only when needed
        ("explicit",    {slots})       one or more written times of day
        ("unscheduled", freq_label)    how-often known, but no time-of-day written
        ("unspecified", "")            nothing about timing at all
    """
    t = _fold(text)
    if _has(t, _AS_NEEDED):
        return "as_needed", None
    slots = {slot for slot, words in _TIME_WORDS.items() if _has(t, words)}
    if re.search(r"\b\d{1,2}\s*a\.?m\b", t):   # clock times, digit-anchored so names never match
        slots.add("morning")
    if re.search(r"\b\d{1,2}\s*p\.?m\b", t):
        slots.add("night")
    if slots:
        return "explicit", slots
    freq = _frequency_label(t)
    if freq:
        return "unscheduled", freq
    return "unspecified", ""


def _build_daily_plan(items):
    """Return (plan, as_directed, unscheduled).

    plan        — {morning/afternoon/night: [names]}, ONLY for explicitly-timed meds.
    as_directed — meds to take "as needed".
    unscheduled — [(name, frequency_label)] for meds with no written time of day; the UI
                  shows these under "Time not specified — follow your doctor's time".
    """
    plan = {"morning": [], "afternoon": [], "night": []}
    as_directed = []
    unscheduled = []
    for it in _as_list(items):
        if isinstance(it, dict):
            if _looks_like_lab(it):
                continue  # lab results aren't part of a dosing schedule
            # RAW name (escaped once per output boundary); NAME excluded from timing text
            # so drug names ending in "am" can't trigger the morning/night scan.
            name = _clean(it.get("name", "")) or "Medicine"
            text = f"{it.get('instructions', '')} {it.get('dosage', '')}"
        elif it in (None, ""):
            continue
        else:
            name, text = _clean(it), ""
        kind, info = _med_timing(text)
        if kind == "as_needed":
            as_directed.append(name)
        elif kind == "explicit":
            for s in info:
                plan[s].append(name)
        else:  # "unscheduled" or "unspecified"
            unscheduled.append((name, info))
    return plan, as_directed, unscheduled


_PLAN_DISCLAIMER = ("This schedule is for organization only and does not replace "
                    "medical advice.")


def _format_plan(items, reminders) -> str:
    plan, as_directed, unscheduled = _build_daily_plan(items)
    rem = [t for t in (_inline(v) for v in _as_list(reminders)) if t]
    if not (any(plan.values()) or as_directed or unscheduled or rem):
        return ""  # nothing schedule-related (e.g. a lab-only report) — collapse the card

    body = ""
    # Explicit times: only show the Morning/Afternoon/Night grid when at least one
    # medicine actually names a time of day — we never fill it by guessing.
    if any(plan.values()):
        meta = [("morning", "🌅 Morning"), ("afternoon", "☀️ Afternoon"), ("night", "🌙 Night")]
        cols = []
        for key, label in meta:
            names = plan[key]
            inner = ("".join(f"<li>{_esc(n)}</li>" for n in names) if names
                     else '<li class="ms-muted">—</li>')
            cols.append(f'<div class="ms-slot"><div class="ms-slot-h">{label}</div>'
                        f'<ul>{inner}</ul></div>')
        body += f'<div class="ms-plan-grid">{"".join(cols)}</div>'

    # No written time of day: list the medicine (with how-often, if known) and tell the
    # user to follow the doctor's prescribed time instead of inventing one.
    if unscheduled:
        lis = []
        for name, freq in unscheduled:
            tag = f' <span class="ms-freq">{_esc(freq)}</span>' if freq else ""
            lis.append(f"<li>{_esc(name)}{tag}</li>")
        body += ('<div class="ms-plan-unspec"><div class="ms-plan-h">🕔 Time not specified</div>'
                 '<p class="ms-plan-sub">Follow your doctor\'s prescribed time.</p>'
                 f'<ul>{"".join(lis)}</ul></div>')

    if as_directed:
        body += ('<div class="ms-plan-note"><b>When needed / as directed:</b> '
                 f'{_esc(", ".join(as_directed))}</div>')

    if rem:
        body += ('<div class="ms-plan-rem"><b>Reminders</b><ul>'
                 + "".join(f"<li>{t}</li>" for t in rem) + "</ul></div>")

    body += f'<div class="ms-plan-disc">{_esc(_PLAN_DISCLAIMER)}</div>'
    return _card("📅 Your daily plan", body, "ms-card--plan")


def _format_warnings(warnings) -> str:
    entries = [t for t in (_inline(v) for v in _as_list(warnings)) if t]
    if not entries:
        return ""  # collapse when there is nothing to flag
    lis = "".join(f"<li>{t}</li>" for t in entries)
    return _card("⚠️ Please check", f'<ul class="ms-list">{lis}</ul>', "ms-card--warn")


def _error_card(title: str, msg: str) -> str:
    return _card(title, f"<p>{_esc(msg)}</p>", "ms-card--error")


EMPTY_STATE = _card(
    "📄 Ready when you are",
    '<p class="ms-muted">Add a photo of your prescription or lab result above, pick a '
    "language, and tap <b>Explain this</b>. You'll get a plain-language summary you can "
    "read or listen to.</p>", "ms-card--empty")
LOADING_STATE = _card(
    "⏳ Reading your document…",
    '<div class="ms-loading"><span class="ms-spinner"></span><span>Understanding the image '
    "and writing a plain-language explanation. The first run can take up to a minute while "
    "the model loads — this isn't frozen.</span></div>", "ms-card--loading")

_AUDIO_HIDDEN = gr.update(value=None, visible=False)


def _build_audio(summary_text: str, language: str):
    if not summary_text:
        return _AUDIO_HIDDEN, ""
    try:
        path = tts.synthesize(summary_text, language)
    except Exception:
        path = None
    if path:
        return gr.update(value=path, visible=True), ""
    reason = tts.unavailable_reason(language)
    return _AUDIO_HIDDEN, (f"🔇 _{reason}_" if reason else "")


# --------------------------------------------------------------------------- #
# Main analysis callback.                                                      #
# --------------------------------------------------------------------------- #
_HIDE = gr.update(visible=False)
_SHOW = gr.update(visible=True)


def _enter_loading():
    # summary, audio, note, meds, plan, warnings, qa_out, ask_group, save_group
    return (LOADING_STATE, _AUDIO_HIDDEN, "", "", "", "", "", _HIDE, _HIDE)


def analyze(image, language, backend_name):
    err = None
    if image is None:
        err = _error_card("📤 No image yet",
                          "Please add a prescription or lab photo first, then tap Explain this.")
    if err is not None:
        return (err, _AUDIO_HIDDEN, "", "", "", "", "", _HIDE, _HIDE, None, None, [])
    try:
        backend = _cached_backend(backend_name)
        raw = backend.generate(image, system_prompt(language), user_instruction(language))
    except BackendError as e:
        return (_error_card("❌ Backend error", str(e)), _AUDIO_HIDDEN, "", "", "", "", "",
                _HIDE, _HIDE, None, None, [])
    except Exception as e:
        return (_error_card("❌ Unexpected error", f"{type(e).__name__}: {e}"), _AUDIO_HIDDEN,
                "", "", "", "", "", _HIDE, _HIDE, None, None, [])

    result = parse_json_safely(raw)
    audio_update, audio_note = _build_audio(_as_text(result.get("plain_summary")).strip(), language)
    return (
        _format_summary(result),
        audio_update,
        audio_note,
        _format_meds(result.get("items")),
        _format_plan(result.get("items"), result.get("reminders")),
        _format_warnings(result.get("warnings")),
        "",              # clear any prior Q&A transcript
        _SHOW,           # reveal ask section
        _SHOW,           # reveal save/share
        result,          # state: parsed result
        image,           # state: image (for Q&A grounding)
        [],              # state: fresh Q&A history
    )


# --------------------------------------------------------------------------- #
# Feature 1 — Ask about this prescription (free-text Q&A, same model path).    #
# --------------------------------------------------------------------------- #
def _qa_system_prompt(language: str) -> str:
    lang = language if language in LANGUAGES else "English"
    return (
        "You are MediScan, a careful assistant helping an ordinary person understand a "
        f"prescription or lab report. Answer the question in plain, simple {lang}, in 2-4 short "
        "sentences. You are NOT a doctor. NEVER do any of the following: diagnose a condition; "
        "prescribe a medicine; tell the person to start, stop, skip, increase, or decrease any "
        "dose; or state that a treatment will or won't work for them. Explain only what the "
        "document already says and give general, factual information. For any decision about "
        "changing treatment, tell them to ask their doctor or pharmacist — do not decide for them. "
        "ALWAYS remind the person to confirm with a licensed doctor or pharmacist. If it could be "
        "an emergency or you are unsure, say so and advise seeing a professional immediately. Base "
        "your answer on the prescription context provided and the image. Write ONLY the answer "
        "text — no JSON."
    )


def _qa_user_instruction(question: str, context: str, language: str) -> str:
    lang = language if language in LANGUAGES else "English"
    return (
        f"Context from the document just analysed:\n{context}\n\n"
        f'The person asks: "{question}"\n\n'
        f"Answer their question in {lang}, in a few short sentences, and remind them to confirm "
        "with a doctor or pharmacist."
    )


def _qa_context(result: dict) -> str:
    lines = []
    s = _as_text(result.get("plain_summary")).strip()
    if s:
        lines.append(f"Summary: {s}")
    for it in _as_list(result.get("items")):
        if isinstance(it, dict):
            lines.append(f"- {_clean(it.get('name',''))}: {_clean(it.get('dosage',''))}; "
                         f"{_clean(it.get('instructions',''))}")
    w = [t for t in (_clean(v) for v in _as_list(result.get("warnings"))) if t]
    if w:
        lines.append("Warnings: " + "; ".join(w))
    return "\n".join(lines)[:2000]


def _render_qa(history) -> str:
    blocks = []
    for q, a in history or []:
        blocks.append(f'<div class="ms-qa"><div class="ms-qa-q">🧑 {_inline(q)}</div>'
                      f'<div class="ms-qa-a">💬 {_paras(a)}</div></div>')
    return "".join(blocks)


def ask(question, result, image, language, backend_name, history):
    history = list(history or [])
    q = (question or "").strip()
    if not q or result is None:
        return _render_qa(history), history, ""
    # Safety gate: red-flag questions get a deterministic emergency answer and never
    # reach the model (so the response can't be softened or hallucinated).
    emergency = safety.emergency_response(q, language)
    if emergency is not None:
        history.append((q, emergency))
        return _render_qa(history), history, ""
    try:
        backend = _cached_backend(backend_name)
        ans = backend.generate(image, _qa_system_prompt(language),
                               _qa_user_instruction(q, _qa_context(result), language))
        ans = (ans or "").strip() or "I couldn't find an answer — please ask a pharmacist."
    except BackendError as e:
        ans = f"Sorry — the model couldn't answer right now ({e})."
    except Exception as e:
        ans = f"Sorry — something went wrong ({type(e).__name__})."
    history.append((q, ans))
    return _render_qa(history), history, ""


# --------------------------------------------------------------------------- #
# Feature 3 — Save as PDF / Share (offline, fpdf2 + bundled Inter).            #
# --------------------------------------------------------------------------- #
_DISCLAIMER_TXT = ("MediScan helps you understand a prescription or lab result. It is NOT a "
                   "substitute for a licensed doctor or pharmacist. Always confirm medications, "
                   "doses, and interactions with a qualified professional. Not for emergencies.")


class _PDF:
    """Tiny fpdf2 wrapper — Inter font, palette, and a disclaimer footer."""

    def __init__(self):
        from fpdf import FPDF

        class _Doc(FPDF):
            def footer(self):
                self.set_y(-16)
                self.set_font("Inter", "", 7.5)
                self.set_text_color(0x8a, 0x97, 0x8f)
                self.multi_cell(self.epw, 3.6, _DISCLAIMER_TXT, align="C",
                                new_x="LMARGIN", new_y="NEXT")

        self.pdf = _Doc(format="A4")
        self.pdf.add_font("Inter", "", _INTER_REGULAR)
        self.pdf.add_font("Inter", "B", _INTER_BOLD)
        self.pdf.set_auto_page_break(True, margin=22)
        self.pdf.add_page()

    def _ink(self, c): self.pdf.set_text_color(*c)

    def _line(self, t, h):
        # every block starts at the left margin on a new line (avoids cursor drift)
        self.pdf.multi_cell(self.pdf.epw, h, t, new_x="LMARGIN", new_y="NEXT")

    def title(self, t):
        p = self.pdf
        p.set_font("Inter", "B", 19); self._ink((0x18, 0x24, 0x20))
        self._line(t, 8.5); p.ln(1)
        p.set_font("Inter", "", 9.5); self._ink((0x8a, 0x97, 0x8f))
        self._line(f"Generated by MediScan · {date.today().isoformat()}", 5); p.ln(3)

    def heading(self, t):
        p = self.pdf
        if p.get_y() > p.h - 45:
            p.add_page()
        p.ln(2); p.set_font("Inter", "B", 13); self._ink((0x0e, 0x88, 0x5f))
        self._line(t, 6.5); p.ln(1)

    def para(self, t, size=11, ink=(0x18, 0x24, 0x20)):
        p = self.pdf
        p.set_font("Inter", "", size); self._ink(ink)
        self._line(t, 5.6); p.ln(1)

    def bullet(self, t, size=11):
        p = self.pdf
        p.set_font("Inter", "", size); self._ink((0x18, 0x24, 0x20))
        self._line(f"•  {t}", 5.4)

    def output(self, path):
        self.pdf.output(path)


def _build_pdf(result: dict, language: str) -> str:
    doc = _PDF()
    doc.title("Your prescription, explained")

    summary = _as_text(result.get("plain_summary")).strip()
    if summary:
        doc.heading("Summary"); doc.para(summary)

    items = _as_list(result.get("items"))
    meds = [it for it in items if isinstance(it, dict)] or items
    if meds:
        doc.heading("Medicines")
        for it in meds:
            if isinstance(it, dict):
                name, dose = _clean(it.get("name", "")), _clean(it.get("dosage", ""))
                instr = _clean(it.get("instructions", ""))
                line = name + (f" — {dose}" if dose else "")
                doc.para(line, size=11.5, ink=(0x18, 0x24, 0x20))
                if instr:
                    doc.para(instr, size=10, ink=(0x5c, 0x6b, 0x64))
            elif it not in (None, ""):
                doc.bullet(_clean(it))

    plan, as_directed, unscheduled = _build_daily_plan(result.get("items"))
    if any(plan.values()) or as_directed or unscheduled:
        doc.heading("Daily plan")
        for key, label in (("morning", "Morning"), ("afternoon", "Afternoon"), ("night", "Night")):
            if plan[key]:
                doc.para(f"{label}: {', '.join(plan[key])}", size=11)
        if unscheduled:
            doc.para("Time not specified — follow your doctor's prescribed time:", size=11)
            for name, freq in unscheduled:
                doc.bullet(name + (f" ({freq})" if freq else ""), size=10.5)
        if as_directed:
            doc.para(f"When needed / as directed: {', '.join(as_directed)}", size=11,
                     ink=(0x5c, 0x6b, 0x64))
        doc.para(_PLAN_DISCLAIMER, size=9, ink=(0x8a, 0x97, 0x8f))

    warns = [t for t in (_clean(v) for v in _as_list(result.get("warnings"))) if t]
    if warns:
        doc.heading("Please check")
        for w in warns:
            doc.bullet(w)

    rems = [t for t in (_clean(v) for v in _as_list(result.get("reminders"))) if t]
    if rems:
        doc.heading("Reminders")
        for r in rems:
            doc.bullet(r)

    path = _new_out_path(".pdf")
    doc.output(path)
    return path


def _build_txt(result: dict) -> str:
    lines = ["MediScan — your prescription, explained", "=" * 42, ""]
    s = _as_text(result.get("plain_summary")).strip()
    if s:
        lines += ["SUMMARY", s, ""]
    meds = _as_list(result.get("items"))
    if meds:
        lines.append("MEDICINES")
        for it in meds:
            if isinstance(it, dict):
                nm, ds = _clean(it.get("name", "")), _clean(it.get("dosage", ""))
                ins = _clean(it.get("instructions", ""))
                lines.append(f"- {nm}" + (f" ({ds})" if ds else "") + (f": {ins}" if ins else ""))
            elif it not in (None, ""):
                lines.append(f"- {_clean(it)}")
        lines.append("")
    plan, as_directed, unscheduled = _build_daily_plan(result.get("items"))
    if any(plan.values()) or as_directed or unscheduled:
        lines.append("DAILY PLAN")
        for key, label in (("morning", "Morning"), ("afternoon", "Afternoon"), ("night", "Night")):
            if plan[key]:
                lines.append(f"  {label}: {', '.join(plan[key])}")
        if unscheduled:
            lines.append("  Time not specified (follow your doctor's prescribed time):")
            for name, freq in unscheduled:
                lines.append(f"    - {name}" + (f" ({freq})" if freq else ""))
        if as_directed:
            lines.append(f"  When needed / as directed: {', '.join(as_directed)}")
        lines.append(f"  ({_PLAN_DISCLAIMER})")
        lines.append("")
    warns = [t for t in (_clean(v) for v in _as_list(result.get("warnings"))) if t]
    if warns:
        lines.append("PLEASE CHECK")
        lines += [f"- {w}" for w in warns] + [""]
    rems = [t for t in (_clean(v) for v in _as_list(result.get("reminders"))) if t]
    if rems:
        lines.append("REMINDERS")
        lines += [f"- {r}" for r in rems] + [""]
    lines += ["-" * 42, _DISCLAIMER_TXT]
    path = _new_out_path(".txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def save_pdf(result, language):
    if not result:
        return None
    try:
        return _build_pdf(result, language)
    except Exception:
        return None


def save_txt(result):
    if not result:
        return None
    try:
        return _build_txt(result)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# UI                                                                           #
# --------------------------------------------------------------------------- #
CHIPS = ["Can I take it with food?", "What if I miss a dose?", "Any side effects?"]
# Radio: show a pretty Yorùbá label but keep the value "Yoruba" (backend/tts expect it).
LANG_CHOICES = [("English", "English"), ("Yorùbá", "Yoruba")]

# delete_cache=(freq, age): Gradio periodically purges its upload cache so patient
# photos don't linger on disk (privacy). Runs every hour, removing files >1h old.
with gr.Blocks(title="MediScan", delete_cache=(3600, 3600)) as demo:
    state_result = gr.State(None)
    state_image = gr.State(None)
    state_qa = gr.State([])

    gr.HTML(
        '<div class="ms-title">🩺 MediScan</div>'
        '<div class="ms-tag">Understand your prescription or lab result</div>'
        '<div><span class="ms-badge"><span class="dot"></span>'
        "Works 100% offline · Powered by Gemma 4</span></div>",
        elem_id="ms-header",
    )

    with gr.Column(elem_id="ms-input-panel"):
        image_in = gr.Image(type="pil", label="Add a photo of your prescription / lab result",
                            height=230, elem_classes=["ms-image"])
        language_in = gr.Radio(LANG_CHOICES, value="English", label="Language",
                               elem_classes=["ms-lang"])
        with gr.Accordion("⚙️ Advanced", open=False, elem_id="ms-advanced"):
            backend_in = gr.Dropdown(BACKENDS, value=DEFAULT_BACKEND, label="Model backend",
                                     elem_id="ms-backend")
        go = gr.Button("🔎  Explain this", variant="primary", elem_id="ms-go")

    # results
    summary_out = gr.HTML(EMPTY_STATE, elem_classes=["result-slot"])
    audio_out = gr.Audio(label="🔊 Listen to the summary", type="filepath",
                         interactive=False, visible=False, elem_id="ms-audio")
    audio_note = gr.Markdown(elem_id="ms-note")
    meds_out = gr.HTML(elem_classes=["result-slot"])
    plan_out = gr.HTML(elem_classes=["result-slot"])
    warnings_out = gr.HTML(elem_classes=["result-slot"])

    # Feature 1 — Ask
    with gr.Group(visible=False, elem_id="ms-ask-card") as ask_group:
        gr.HTML('<div class="ms-card" style="margin-top:14px"><div class="ms-card__title">💬 Ask about this prescription</div>'
                '<p class="ms-ask-sub">Ask a question about your medicines. This is general '
                "guidance — always confirm with a doctor or pharmacist.</p></div>",
                elem_id="ms-ask-head")
        with gr.Row(elem_classes=["ms-chips"]):
            chip_btns = [gr.Button(c, elem_classes=["ms-chip"], size="sm") for c in CHIPS]
        question_in = gr.Textbox(placeholder="Type your question…", label="", show_label=False,
                                 lines=1, elem_id="ms-question")
        ask_btn = gr.Button("Ask", elem_id="ms-ask-btn")
        qa_out = gr.HTML()

    # Feature 3 — Save / Share
    with gr.Group(visible=False) as save_group:
        with gr.Row(elem_id="ms-save-row"):
            pdf_btn = gr.DownloadButton("📄  Save as PDF", elem_id="ms-pdf-btn")
            txt_btn = gr.DownloadButton("💬  Share as text", elem_id="ms-txt-btn")

    gr.Markdown(DISCLAIMER, elem_id="ms-disclaimer")

    _ANALYZE_OUT = [summary_out, audio_out, audio_note, meds_out, plan_out, warnings_out,
                    qa_out, ask_group, save_group, state_result, state_image, state_qa]
    _LOADING_OUT = [summary_out, audio_out, audio_note, meds_out, plan_out, warnings_out,
                    qa_out, ask_group, save_group]

    go.click(fn=_enter_loading, inputs=None, outputs=_LOADING_OUT, queue=False).then(
        fn=analyze, inputs=[image_in, language_in, backend_in], outputs=_ANALYZE_OUT,
        show_progress="minimal", show_progress_on=[summary_out], api_name="analyze",
    )

    _ASK_IN = [question_in, state_result, state_image, language_in, backend_in, state_qa]
    _ASK_OUT = [qa_out, state_qa, question_in]
    ask_btn.click(fn=ask, inputs=_ASK_IN, outputs=_ASK_OUT)
    question_in.submit(fn=ask, inputs=_ASK_IN, outputs=_ASK_OUT)
    for btn, text in zip(chip_btns, CHIPS):
        btn.click(fn=lambda t=text: t, inputs=None, outputs=question_in).then(
            fn=ask, inputs=_ASK_IN, outputs=_ASK_OUT)

    pdf_btn.click(fn=save_pdf, inputs=[state_result, language_in], outputs=pdf_btn)
    txt_btn.click(fn=save_txt, inputs=[state_result], outputs=txt_btn)


if __name__ == "__main__":
    demo.launch(
        theme=THEME, css=CSS, head=FORCE_LIGHT_HEAD,
        allowed_paths=[FONTS_DIR, _OUT_DIR],
        server_name=os.getenv("MEDISCAN_HOST", "127.0.0.1"),
        server_port=int(os.getenv("MEDISCAN_PORT", "7860")),
        show_error=True,
    )
