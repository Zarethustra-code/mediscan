"""
MediScan — Gradio UI.

Flow: upload a prescription/lab image -> send image + medical prompt to Gemma 4
(via the selected backend: HF Transformers / Ollama / Google) -> model returns
STRICT JSON -> parse safely -> render in clear sections.

Run:  python app.py            (defaults to the Ollama backend — see DEFAULT_BACKEND)
      MEDISCAN_BACKEND=hf python app.py      (local HF Transformers Gemma 4)
"""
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


# ---------- rendering helpers ----------

def _format_items(items) -> str:
    if not items:
        return "### 💊 Items\n_None detected._"
    rows = ["### 💊 Items", "", "| Name | Dosage | Instructions | Purpose |",
            "|---|---|---|---|"]
    for it in items:
        if isinstance(it, dict):
            vals = (it.get("name", ""), it.get("dosage", ""),
                    it.get("instructions", ""), it.get("purpose", ""))
        else:
            vals = (str(it), "", "", "")
        cells = [str(c).replace("|", "\\|").replace("\n", " ") for c in vals]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _format_list(title: str, emoji: str, values) -> str:
    if not values:
        return f"### {emoji} {title}\n_None._"
    return "\n".join([f"### {emoji} {title}", ""] + [f"- {v}" for v in values])


def _format_summary(result: dict) -> str:
    summary = result.get("plain_summary") or "_No summary returned._"
    banner = ""
    if not result.get("_ok", True):
        banner = ("> ⚠️ The model did not return clean JSON, so the text below is its "
                  "raw reply. See the debug panel.\n\n")
    return f"### 📝 Plain-language summary\n{banner}{summary}"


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

def analyze(image, language, backend_name):
    if image is None:
        return ("### 📝 Plain-language summary\n_Please upload an image first._",
                "", "", "", "", _AUDIO_HIDDEN, "")

    try:
        backend = _cached_backend(backend_name)
        raw = backend.generate(image, system_prompt(language), user_instruction(language))
    except BackendError as e:
        return (f"### ❌ Backend error\n{e}", "", "", "", "", _AUDIO_HIDDEN, "")
    except Exception as e:  # never let the UI crash
        return (f"### ❌ Unexpected error\n`{type(e).__name__}: {e}`", "", "", "", "",
                _AUDIO_HIDDEN, "")

    result = parse_json_safely(raw)
    debug = result.get("_raw") or json.dumps(result, indent=2, ensure_ascii=False)
    audio_update, audio_caption = _build_audio(
        (result.get("plain_summary") or "").strip(), language)
    return (
        _format_summary(result),
        _format_items(result.get("items")),
        _format_list("Warnings", "⚠️", result.get("warnings")),
        _format_list("Reminders", "⏰", result.get("reminders")),
        debug,
        audio_update,
        audio_caption,
    )


# ---------- UI ----------

with gr.Blocks(title="MediScan") as demo:
    gr.Markdown("# 🩺 MediScan\nUnderstand a prescription or lab report from a photo — "
                "powered by **Gemma 4** running locally.")
    gr.Markdown(DISCLAIMER)  # persistent disclaimer (top)

    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="pil", label="Upload prescription / lab image")
            with gr.Row():
                language_in = gr.Radio(
                    LANGUAGES, value="English", label="Output language",
                    info="Explanations are written in this language; drug/test names stay original.",
                )
                backend_in = gr.Dropdown(BACKENDS, value=DEFAULT_BACKEND, label="Model backend")
            go = gr.Button("Explain this", variant="primary")
            gr.Markdown("_hf = local Transformers Gemma 4 · ollama = local Ollama · "
                        "google = Gemini API (stub)_")

        with gr.Column(scale=2):
            summary_out = gr.Markdown()
            audio_out = gr.Audio(label="🔊 Listen to the summary", type="filepath",
                                 interactive=False, visible=False)
            audio_note = gr.Markdown()  # shown only when audio isn't available
            items_out = gr.Markdown()
            warnings_out = gr.Markdown()
            reminders_out = gr.Markdown()
            with gr.Accordion("🔧 Raw model output (debug)", open=False):
                raw_out = gr.Code(label="raw", language="json")

    gr.Markdown("---")
    gr.Markdown(DISCLAIMER)  # persistent disclaimer (bottom)

    go.click(
        fn=analyze,
        inputs=[image_in, language_in, backend_in],
        outputs=[summary_out, items_out, warnings_out, reminders_out, raw_out,
                 audio_out, audio_note],
        api_name="analyze",
    )


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("MEDISCAN_HOST", "127.0.0.1"),
        server_port=int(os.getenv("MEDISCAN_PORT", "7860")),
        show_error=True,
    )
