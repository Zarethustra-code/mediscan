"""
MediScan — Gradio UI (modern dark theme).

Flow: upload a prescription/lab image -> send image + medical prompt to Gemma 4
(via the selected backend: HF Transformers / Ollama / Google) -> model returns
STRICT JSON -> parse safely -> render in polished dark cards. The optional summary
audio (offline TTS) plays under the summary.

Presentation only: the backend contract, the JSON keys, and the analyze() callback's
7 outputs (in order: summary, items, warnings, reminders, raw-debug, audio, audio-note)
are unchanged.

Run:  python app.py            (defaults to the Ollama backend — see DEFAULT_BACKEND)
      MEDISCAN_BACKEND=hf python app.py      (local HF Transformers Gemma 4)
"""
import html
import json
import os

import gradio as gr

import tts
from model_backend import BackendError, get_backend, parse_json_safely
from prompts import DISCLAIMER, LANGUAGES, system_prompt, user_instruction

# The library factory defaults to "hf" (per spec); for the live demo we default the
# UI to the backend that's guaranteed ready on this box. Override with MEDISCAN_BACKEND.
DEFAULT_BACKEND = os.getenv("MEDISCAN_BACKEND", "ollama")
BACKENDS = ["ollama", "hf", "google"]

# Cache one backend instance per name so the HF model loads once, not per request.
_BACKEND_CACHE: dict = {}


def _cached_backend(name: str):
    if name not in _BACKEND_CACHE:
        _BACKEND_CACHE[name] = get_backend(name)
    return _BACKEND_CACHE[name]


# --------------------------------------------------------------------------- #
# Dark theme + palette.                                                        #
#   Layer A: force ?__theme=dark (below) so Gradio's built-in chrome is dark.  #
#   Layer B: the theme sets every surface token AND its _dark twin to the same #
#     charcoal, so the app stays dark even in embed/light mode. Colors are     #
#     finalized by the CSS block. Fonts are offline system stacks (NO          #
#     GoogleFont, which would fetch from a CDN).                               #
# --------------------------------------------------------------------------- #
PAGE, PAGE_2, CARD, CARD_2 = "#0e1116", "#141922", "#1b2230", "#171d28"
BORDER, TEXT, DIM = "#2a3346", "#e6e9ef", "#9aa4b2"
ACCENT, ACCENT_HOVER = "#2dd4bf", "#14b8a6"
ACCENT_TEXT, ACCENT_INK = "#5eead4", "#06231f"

_SANS = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "Helvetica Neue",
         "Arial", "Noto Sans", "Liberation Sans", "system-ui", "sans-serif"]
_MONO = ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "Liberation Mono", "monospace"]

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    secondary_hue=gr.themes.colors.cyan,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    spacing_size=gr.themes.sizes.spacing_lg,
    font=_SANS, font_mono=_MONO,
).set(
    # surfaces (base AND _dark identical -> charcoal in any mode, no flash)
    body_background_fill=PAGE, body_background_fill_dark=PAGE,
    background_fill_primary=PAGE, background_fill_primary_dark=PAGE,
    background_fill_secondary=PAGE_2, background_fill_secondary_dark=PAGE_2,
    block_background_fill=CARD, block_background_fill_dark=CARD,
    panel_background_fill=PAGE_2, panel_background_fill_dark=PAGE_2,
    # borders / radius
    block_border_width="1px",
    block_border_color=BORDER, block_border_color_dark=BORDER,
    border_color_primary=BORDER, border_color_primary_dark=BORDER,
    block_radius="14px", button_large_radius="12px", button_small_radius="10px",
    # text
    body_text_color=TEXT, body_text_color_dark=TEXT,
    body_text_color_subdued=DIM, body_text_color_subdued_dark=DIM,
    block_title_text_color=TEXT, block_title_text_color_dark=TEXT,
    block_label_text_color=DIM, block_label_text_color_dark=DIM,
    block_label_background_fill=CARD, block_label_background_fill_dark=CARD,
    link_text_color=ACCENT_TEXT, link_text_color_dark=ACCENT_TEXT,
    # accent
    color_accent=ACCENT,
    color_accent_soft="rgba(45,212,191,.12)", color_accent_soft_dark="rgba(45,212,191,.12)",
    # primary button (teal fill, DARK ink — white-on-teal is unreadable)
    button_primary_background_fill=ACCENT, button_primary_background_fill_dark=ACCENT,
    button_primary_background_fill_hover=ACCENT_HOVER,
    button_primary_background_fill_hover_dark=ACCENT_HOVER,
    button_primary_text_color=ACCENT_INK, button_primary_text_color_dark=ACCENT_INK,
    button_primary_border_color=ACCENT, button_primary_border_color_dark=ACCENT,
    # secondary button (muted)
    button_secondary_background_fill=CARD, button_secondary_background_fill_dark=CARD,
    button_secondary_text_color=TEXT, button_secondary_text_color_dark=TEXT,
    button_secondary_border_color=BORDER, button_secondary_border_color_dark=BORDER,
    # inputs
    input_background_fill=PAGE_2, input_background_fill_dark=PAGE_2,
    input_border_color=BORDER, input_border_color_dark=BORDER,
    input_border_color_focus=ACCENT, input_border_color_focus_dark=ACCENT,
    # gr.Dataframe only (harmless; the items table is server-built HTML, styled in CSS)
    table_border_color=BORDER, table_border_color_dark=BORDER,
    table_even_background_fill=CARD_2, table_even_background_fill_dark=CARD_2,
    table_odd_background_fill=CARD, table_odd_background_fill_dark=CARD,
)

# Force dark WITHOUT a reload: set ?__theme=dark before the app bundle reads it.
# The guard makes it idempotent (no loop); replaceState avoids navigation/flash.
FORCE_DARK_HEAD = """
<script>
(function () {
  var u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'dark') {
    u.searchParams.set('__theme', 'dark');
    history.replaceState(null, '', u.toString());
  }
})();
</script>
"""

CSS = """
:root, .dark, .gradio-container{
  color-scheme: dark;
  --ms-bg:#0e1116; --ms-bg2:#141922; --ms-card:#1b2230; --ms-card-2:#171d28; --ms-input:#10151d;
  --ms-border:#2a3346; --ms-border-soft:rgba(255,255,255,.06);
  --ms-text:#e6e9ef; --ms-dim:#9aa4b2; --ms-faint:#6b7686;
  --ms-accent:#2dd4bf; --ms-accent-hover:#14b8a6; --ms-accent-text:#5eead4;
  --ms-accent-ink:#06231f; --ms-accent-soft:rgba(45,212,191,.12); --ms-focus:#22d3ee;
  --ms-warn:#f59e0b; --ms-warn-head:#fbbf24; --ms-warn-body:#fde68a;
  --ms-warn-bg:rgba(245,158,11,.10); --ms-warn-border:rgba(245,158,11,.42);
  --ms-danger:#f87171; --ms-danger-body:#fca5a5;
  --ms-danger-bg:rgba(248,113,113,.10); --ms-danger-border:rgba(248,113,113,.35);
  --font-sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,
              "Noto Sans","Liberation Sans",system-ui,sans-serif;
  --font-mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;
}

/* ---- base surface ---- */
.gradio-container, body, gradio-app{
  background:radial-gradient(1100px 620px at 50% -12%, #141922 0%, #0e1116 58%) fixed !important;
  color:var(--ms-text) !important; font-family:var(--font-sans) !important;
}
.gradio-container{ max-width:1200px !important; margin:0 auto !important; }
.gradio-container .prose, .gradio-container p, .gradio-container li,
.gradio-container span, .gradio-container label{ color:var(--ms-text); }
footer{ opacity:.5; }
:where(button,a,input,select,textarea,[tabindex]):focus-visible{
  outline:none; box-shadow:0 0 0 2px var(--ms-bg), 0 0 0 4px var(--ms-focus);
}
::selection{ background:rgba(45,212,191,.28); color:#eafffb; }
::-webkit-scrollbar{ width:10px; height:10px; }
::-webkit-scrollbar-track{ background:var(--ms-bg); }
::-webkit-scrollbar-thumb{ background:#2c374a; border-radius:8px; border:2px solid var(--ms-bg); }
::-webkit-scrollbar-thumb:hover{ background:var(--ms-accent); }
@media (prefers-reduced-motion:reduce){ *{ animation:none !important; transition:none !important; } }

/* ---- header ---- */
#ms-header{ padding:6px 2px 2px; }
#ms-header .ms-title{ font-size:30px; font-weight:800; letter-spacing:-.02em; line-height:1.1; }
#ms-header .ms-title b{ color:var(--ms-accent-text); font-weight:800; }
#ms-header .ms-tag{ color:var(--ms-dim); font-size:15px; margin-top:4px; }
#ms-header .ms-badges{ margin-top:12px; }
.ms-badge{ display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px;
  background:var(--ms-accent-soft); border:1px solid rgba(45,212,191,.35);
  color:#a7f3e6; font-size:12.5px; font-weight:600; }
.ms-badge .dot{ width:7px; height:7px; border-radius:999px; background:var(--ms-accent);
  box-shadow:0 0 0 3px rgba(45,212,191,.20); }

/* ---- disclaimer bar (quiet amber rule; the loud amber belongs to Warnings) ---- */
#ms-disclaimer{ background:var(--ms-bg2) !important; border:1px solid var(--ms-border) !important;
  border-left:2px solid rgba(245,158,11,.40) !important;
  border-radius:10px; padding:10px 14px !important; margin:4px 0 8px; }
#ms-disclaimer p{ color:var(--ms-dim) !important; font-size:12.8px; margin:0; }
#ms-disclaimer strong{ color:var(--ms-text) !important; }

/* ---- left panel + inputs ---- */
#ms-left, #ms-right{ gap:14px; }
#ms-left{ background:var(--ms-bg2); border:1px solid var(--ms-border); border-radius:14px;
  padding:16px !important; position:sticky; top:20px; align-self:flex-start; }
#ms-left .block, #ms-left .form{ background:transparent !important; border:none !important; }
#ms-left label span{ color:var(--ms-dim) !important; font-weight:600; }
.ms-image .image-container, .ms-image [data-testid="image"]{
  background:var(--ms-card) !important; border-radius:12px; min-height:230px; }
/* language radio -> segmented pill (falls back to a normal radio if the DOM differs) */
.ms-lang fieldset{ display:flex; gap:6px; padding:4px; background:var(--ms-input);
  border:1px solid var(--ms-border); border-radius:10px; }
.ms-lang fieldset label{ flex:1; justify-content:center; margin:0; padding:8px 10px;
  border-radius:7px; font-size:13.5px; color:var(--ms-dim); cursor:pointer; border:none !important; }
.ms-lang fieldset label:has(input:checked){ background:var(--ms-accent-soft); color:#bff3ea;
  box-shadow:0 0 0 1px rgba(45,212,191,.35) inset; }
.gradio-container input[type="radio"]{ accent-color:var(--ms-accent); }
#ms-backend{ max-width:230px; opacity:.92; }
#ms-backend .secondary-wrap, #ms-backend input, #ms-backend .wrap{ background:var(--ms-card) !important; }
#ms-backend label span{ font-size:12px; color:var(--ms-dim) !important; }
#ms-hint p{ color:var(--ms-dim) !important; font-size:12px; font-style:italic; margin:2px 0 0; }

/* ---- primary button (teal gradient, dark ink) ---- */
#ms-go{ width:100%; margin-top:8px; padding:13px 18px !important; border:none !important;
  border-radius:12px !important; font-size:15.5px !important; font-weight:800 !important;
  color:var(--ms-accent-ink) !important;
  background:linear-gradient(180deg,var(--ms-accent) 0%, var(--ms-accent-hover) 100%) !important;
  box-shadow:0 6px 18px rgba(45,212,191,.20), 0 1px 0 rgba(255,255,255,.25) inset;
  transition:transform .12s ease, box-shadow .15s ease, filter .15s ease; }
#ms-go:hover{ filter:brightness(1.06); box-shadow:0 10px 24px rgba(45,212,191,.32); transform:translateY(-1px); }
#ms-go:active{ transform:translateY(0); filter:brightness(.98); }
#ms-go[disabled], #ms-go.disabled{ filter:grayscale(.3) brightness(.8); cursor:progress; }

/* ---- result slots: gr.HTML wrappers carry no chrome; the card provides it ---- */
.result-slot{ background:transparent !important; border:none !important; padding:0 !important; }
.result-slot:empty{ display:none; }

/* ---- cards ---- */
.ms-card{ background:var(--ms-card); border:1px solid var(--ms-border); border-radius:14px;
  padding:16px 18px; margin-bottom:14px; box-shadow:0 2px 10px rgba(0,0,0,.25); }
.ms-card__title{ display:flex; align-items:center; gap:8px; margin-bottom:10px;
  font-size:15px; font-weight:700; color:var(--ms-text); }
.ms-card__body p{ color:var(--ms-text); line-height:1.6; margin:0 0 8px; font-size:15px; }
.ms-card__body p:last-child{ margin-bottom:0; }
.ms-muted{ color:var(--ms-dim) !important; font-style:italic; }
.ms-card--summary{ border-left:3px solid var(--ms-accent); }
.ms-card--summary .ms-card__body p{ font-size:15.5px; }
.ms-card--reminders{ border-left:3px solid var(--ms-focus); }
.ms-list{ margin:0; padding-left:18px; }
.ms-list li{ margin:5px 0; line-height:1.55; color:var(--ms-text); }
/* raw-JSON banner inside the summary card = red (errors), distinct from amber warnings */
.ms-note{ background:var(--ms-danger-bg); border:1px solid var(--ms-danger-border);
  color:var(--ms-danger-body); border-radius:8px; padding:8px 10px; font-size:13px; margin-bottom:10px; }

/* ---- items table (dark header + zebra + wrap; server-built HTML) ---- */
.ms-table-wrap{ overflow-x:auto; border-radius:10px; border:1px solid var(--ms-border); }
.ms-table{ width:100%; border-collapse:collapse; font-size:13.5px; }
.ms-table thead th{ background:#222b3d; color:#cbd5e1; text-align:left; font-weight:700;
  padding:10px 12px; border-bottom:2px solid var(--ms-accent); white-space:nowrap; }
.ms-table tbody td{ padding:10px 12px; color:var(--ms-text); vertical-align:top; line-height:1.5;
  border-bottom:1px solid var(--ms-border-soft); word-break:break-word; overflow-wrap:anywhere; }
.ms-table tbody tr:nth-child(even){ background:var(--ms-card-2); }
.ms-table tbody tr:hover{ background:rgba(45,212,191,.06); }
.ms-table tbody tr:last-child td{ border-bottom:none; }
.ms-table td:first-child{ font-weight:600; color:#d7fbf3; }

/* ---- warnings: the loudest signal on the page ---- */
.ms-card--warn{ background:var(--ms-warn-bg); border:1px solid var(--ms-warn-border);
  border-left:4px solid var(--ms-warn);
  box-shadow:0 0 0 1px rgba(245,158,11,.08), 0 2px 10px rgba(0,0,0,.25); }
.ms-card--warn .ms-card__title{ color:var(--ms-warn-head); }
.ms-card--warn .ms-list li{ color:var(--ms-warn-body); }
.ms-card--warn .ms-list li::marker{ color:var(--ms-warn); }
/* reserved red variant for backend/error cards */
.ms-card--error{ background:var(--ms-danger-bg); border:1px solid var(--ms-danger-border);
  border-left:4px solid var(--ms-danger); }
.ms-card--error .ms-card__title{ color:var(--ms-danger); }
.ms-card--error .ms-card__body p{ color:var(--ms-danger-body); }

/* ---- empty + loading states ---- */
.ms-card--empty, .ms-card--loading{ border-style:dashed; background:var(--ms-bg2); }
.ms-loading{ display:flex; align-items:center; gap:12px; color:var(--ms-dim); }
.ms-spinner{ width:20px; height:20px; flex:none; border-radius:999px;
  border:3px solid rgba(45,212,191,.25); border-top-color:var(--ms-accent);
  animation:ms-spin .8s linear infinite; }
@keyframes ms-spin{ to{ transform:rotate(360deg); } }

/* ---- audio + note + debug ---- */
#ms-audio{ background:var(--ms-card) !important; border:1px solid var(--ms-border) !important; border-radius:12px; }
#ms-audio label span{ color:var(--ms-dim) !important; }
#ms-note p{ color:var(--ms-dim) !important; font-size:12.5px; font-style:italic; margin:-6px 2px 8px; }
#ms-debug{ background:var(--ms-bg2) !important; border:1px solid var(--ms-border) !important; border-radius:12px; }
#ms-debug .cm-editor, #ms-debug code, #ms-debug pre{ font-family:var(--font-mono) !important; background:#0b0f16 !important; }

/* ---- responsive ---- */
@media (max-width:860px){
  #ms-left{ position:static; }
  .gradio-container{ padding:16px !important; }
  #ms-header .ms-title{ font-size:25px; }
}
"""


# --------------------------------------------------------------------------- #
# HTML render helpers (presentation). Model text is always html.escape()d.     #
# --------------------------------------------------------------------------- #
def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def _inline(v) -> str:
    """One-line, escaped cell/list text."""
    return _esc(v).replace("\n", " ").strip()


def _as_list(v):
    """Coerce a JSON field to a list. Lists/tuples pass through; a lone scalar or
    string becomes a single-element list; falsy -> []. Small models sometimes emit
    a bare string/number where the schema asks for an array — this keeps the UI from
    iterating a string character-by-character (or crashing on a non-iterable)."""
    if isinstance(v, (list, tuple)):
        return list(v)
    return [] if not v else [v]


def _as_text(v) -> str:
    """Coerce plain_summary to text: None/'' -> ''; a list of sentences -> joined;
    anything else -> str(). Guards .strip() against a non-string model value."""
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return str(v)


def _paras(text: str) -> str:
    """Escaped multi-paragraph body (blank line -> new paragraph, newline -> <br>)."""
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
        note = ('<div class="ms-note">⚠️ The model did not return clean JSON, so this is '
                'its raw reply — see the debug panel below.</div>')
    body = note + (_paras(summary) if summary else '<p class="ms-muted">No summary returned.</p>')
    return _card("📝 Plain-language summary", body, "ms-card--summary")


def _format_items(items) -> str:
    rows = []
    for it in _as_list(items):
        if isinstance(it, dict):
            vals = (it.get("name", ""), it.get("dosage", ""),
                    it.get("instructions", ""), it.get("purpose", ""))
        elif it in (None, ""):
            continue  # skip a null / blank list element instead of rendering "None"
        else:
            vals = (it, "", "", "")  # a bare string/number item -> one named row
        cells = "".join(f"<td>{_inline(v)}</td>" for v in vals)
        rows.append(f"<tr>{cells}</tr>")
    if not rows:
        body = '<p class="ms-muted">No medications or lab tests detected.</p>'
    else:
        body = (
            '<div class="ms-table-wrap"><table class="ms-table">'
            "<thead><tr><th>Name</th><th>Dosage</th><th>Instructions</th><th>Purpose</th></tr></thead>"
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )
    return _card("💊 Medications &amp; tests", body, "ms-card--items")


def _format_list_card(title: str, values, cls: str) -> str:
    entries = [t for t in (_inline(v) for v in _as_list(values)) if t]
    if not entries:
        body = '<p class="ms-muted">None.</p>'
    else:
        lis = "".join(f"<li>{t}</li>" for t in entries)
        body = f'<ul class="ms-list">{lis}</ul>'
    return _card(title, body, cls)


def _error_card(title: str, msg: str) -> str:
    return _card(title, f"<p>{_esc(msg)}</p>", "ms-card--error")


# Empty (before any analysis) and loading placeholders live in the summary slot.
EMPTY_STATE = _card(
    "📋 Ready when you are",
    '<p class="ms-muted">Upload a prescription or lab photo on the left and press '
    "<b>Explain this</b>. MediScan will read it and explain it in plain language — "
    "and can read the summary aloud.</p>",
    "ms-card--empty",
)
LOADING_STATE = _card(
    "⏳ Analyzing…",
    '<div class="ms-loading"><span class="ms-spinner"></span>'
    "<span>Reading your image and writing a plain-language explanation. The first run "
    "can take up to a minute while the model loads — this isn't frozen.</span></div>",
    "ms-card--loading",
)

# Hide the audio player when there's nothing to play. Reused across return paths.
_AUDIO_HIDDEN = gr.update(value=None, visible=False)


def _build_audio(summary_text: str, language: str):
    """
    Turn the plain-language summary into offline speech. Returns
    (audio_component_update, caption_markdown). TTS is fully decoupled: any failure
    just hides the player and shows a short note — it never blocks the text results.
    """
    if not summary_text:
        return _AUDIO_HIDDEN, ""
    try:
        path = tts.synthesize(summary_text, language)  # None if unavailable; never raises
    except Exception:  # defense-in-depth — tts already swallows its own errors
        path = None
    if path:
        return gr.update(value=path, visible=True), ""
    reason = tts.unavailable_reason(language)
    return _AUDIO_HIDDEN, (f"🔇 _{reason}_" if reason else "")


# ---------- main callback ----------

def _enter_loading():
    """First step of the click chain: show the loading card instantly."""
    return (LOADING_STATE, "", "", "", "", _AUDIO_HIDDEN, "")


def analyze(image, language, backend_name):
    if image is None:
        return (_card("📤 No image yet",
                      '<p class="ms-muted">Please upload a prescription or lab image first.</p>',
                      "ms-card--empty"),
                "", "", "", "", _AUDIO_HIDDEN, "")

    try:
        backend = _cached_backend(backend_name)
        raw = backend.generate(image, system_prompt(language), user_instruction(language))
    except BackendError as e:
        return (_error_card("❌ Backend error", str(e)), "", "", "", "", _AUDIO_HIDDEN, "")
    except Exception as e:  # never let the UI crash
        return (_error_card("❌ Unexpected error", f"{type(e).__name__}: {e}"),
                "", "", "", "", _AUDIO_HIDDEN, "")

    result = parse_json_safely(raw)
    debug = result.get("_raw") or json.dumps(result, indent=2, ensure_ascii=False)
    audio_update, audio_caption = _build_audio(
        _as_text(result.get("plain_summary")).strip(), language)
    # Amber alert styling only when warnings actually exist, so amber stays the
    # single loudest signal on the page. _as_list guards against a non-list value.
    warn_vals = _as_list(result.get("warnings"))
    warnings_card = _format_list_card("⚠️ Warnings", warn_vals,
                                      "ms-card--warn" if warn_vals else "")
    return (
        _format_summary(result),
        _format_items(result.get("items")),
        warnings_card,
        _format_list_card("⏰ Reminders", result.get("reminders"), "ms-card--reminders"),
        debug,
        audio_update,
        audio_caption,
    )


# ---------- UI ----------

with gr.Blocks(title="MediScan") as demo:
    gr.HTML(
        '<div class="ms-title">🩺 <b>MediScan</b></div>'
        '<div class="ms-tag">Understand a prescription or lab report from a photo — '
        "in plain language, running entirely on your machine.</div>"
        '<div class="ms-badges"><span class="ms-badge"><span class="dot"></span>'
        "Runs 100% offline · Powered by Gemma 4</span></div>",
        elem_id="ms-header",
    )
    gr.Markdown(DISCLAIMER, elem_id="ms-disclaimer")  # persistent disclaimer

    with gr.Row(equal_height=False):
        with gr.Column(scale=4, elem_id="ms-left"):
            image_in = gr.Image(type="pil", label="Upload prescription / lab image",
                                height=260, elem_classes=["ms-image"])
            language_in = gr.Radio(
                LANGUAGES, value="English", label="Output language",
                info="Explanations are written in this language; drug/test names stay original.",
                elem_classes=["ms-lang"],
            )
            backend_in = gr.Dropdown(BACKENDS, value=DEFAULT_BACKEND,
                                     label="Model backend", elem_id="ms-backend")
            go = gr.Button("🔎  Explain this", variant="primary", elem_id="ms-go")
            gr.Markdown("_hf = local Transformers Gemma 4 · ollama = local Ollama · "
                        "google = Gemini API (stub)_", elem_id="ms-hint")

        with gr.Column(scale=6, elem_id="ms-right"):
            summary_out = gr.HTML(EMPTY_STATE, elem_classes=["result-slot"])
            audio_out = gr.Audio(label="🔊 Listen to the summary", type="filepath",
                                 interactive=False, visible=False, elem_id="ms-audio")
            audio_note = gr.Markdown(elem_id="ms-note")  # shown only when audio unavailable
            items_out = gr.HTML(elem_classes=["result-slot"])
            warnings_out = gr.HTML(elem_classes=["result-slot"])
            reminders_out = gr.HTML(elem_classes=["result-slot"])
            with gr.Accordion("🔧 Raw model output (debug)", open=False, elem_id="ms-debug"):
                raw_out = gr.Code(label="raw", language="json")

    _OUTPUTS = [summary_out, items_out, warnings_out, reminders_out, raw_out,
                audio_out, audio_note]

    # Two-step: show the loading card instantly (queue=False), then run the model.
    go.click(fn=_enter_loading, inputs=None, outputs=_OUTPUTS, queue=False).then(
        fn=analyze,
        inputs=[image_in, language_in, backend_in],
        outputs=_OUTPUTS,
        show_progress="minimal",
        show_progress_on=[summary_out],
        api_name="analyze",
    )


if __name__ == "__main__":
    demo.launch(
        theme=THEME, css=CSS, head=FORCE_DARK_HEAD,  # Gradio 6: these live on launch()
        server_name=os.getenv("MEDISCAN_HOST", "127.0.0.1"),
        server_port=int(os.getenv("MEDISCAN_PORT", "7860")),
        show_error=True,
    )
