# 🩺 MediScan

Upload a photo of a **prescription or lab report** and get a plain-language explanation,
powered by **Gemma 4**'s native multimodal (vision) understanding — running **locally**.
Built for the *Build With Gemma* hackathon.

> ⚠️ **MediScan helps you _understand_ a prescription or lab result. It is NOT a substitute
> for a licensed doctor or pharmacist.** Always confirm medications, doses, and interactions
> with a qualified professional. Never treat its output as a diagnosis. Not for emergencies.

---

## What it does

1. Reads the image with Gemma 4 (medications + dosage + frequency, or lab values).
2. Explains it in plain language — **English or Yoruba**.
3. Flags **warnings** (abnormal values, dosage cautions, "see a doctor").
4. Produces **reminders** (a simple intake list).
5. **Reads the plain-language summary aloud** — offline text-to-speech, so users with
   low literacy or poor eyesight can *listen* instead of read (see below).
6. **💬 Ask** follow-up questions about the prescription in plain language (English/Yorùbá).
7. **📅 Daily plan** — a Morning / Afternoon / Night schedule derived from the medicines.
8. **📄 Save as PDF / Share** — a clean one-page offline PDF (or plain-text) of the result.

The UI is a calm **light** single-column layout (mobile-friendly) using the **Inter** font,
which is **bundled locally** (no Google Fonts / CDN — fully offline).

The model returns strict JSON that the UI renders in sections:

```json
{
  "items":         [{ "name": "...", "dosage": "...", "instructions": "...", "purpose": "..." }],
  "warnings":      ["..."],
  "plain_summary": "...",
  "reminders":     ["..."]
}
```

## Swappable model backend

The app talks to one interface (`model_backend.ModelBackend.generate`). Pick the backend
with the `MEDISCAN_BACKEND` env var:

| `MEDISCAN_BACKEND` | Adapter | Status | Notes |
|---|---|---|---|
| `hf` (default) | HuggingFace Transformers, local GPU | **implemented** | Gemma 4 loaded 4-bit NF4 to fit a 12 GB card |
| `ollama` | Local Ollama `/v1` | **implemented** ✅ verified | Offline; `gemma4:12b` (`vision` capable) |
| `google` | Google AI Studio / Gemini API | **stub** | Correct request shapes + TODOs in the code |

Per-backend env config:

```
MEDISCAN_HF_MODEL_ID    google/gemma-4-E4B-it     MEDISCAN_HF_LOAD_4BIT   1
MEDISCAN_OLLAMA_MODEL   gemma4:12b                MEDISCAN_OLLAMA_URL     http://localhost:11434
MEDISCAN_GOOGLE_MODEL   gemini-2.5-flash          GOOGLE_API_KEY          <your key>
```

---

## Setup (Linux, NVIDIA GPU)

**PyTorch first, separately** — install the CUDA build from <https://pytorch.org> so you get
a GPU wheel (this box already has `torch 2.12.1+cu130`). Then the rest, with torch pinned so
pip can't swap your CUDA build:

```bash
python -m venv .venv && source .venv/bin/activate     # or reuse an env that has torch
printf 'torch==2.12.1\n' > /tmp/c.txt                 # pin your installed torch version
pip install -c /tmp/c.txt -r requirements.txt
```

### Get a model

- **Ollama path (fastest, offline):** `ollama pull gemma4:12b` (~7.6 GB; needs Ollama ≥ 0.30.5).
- **HuggingFace path (primary):** the model auto-downloads on first run from
  `google/gemma-4-E4B-it` (~16 GB fp16; the repo is **open**, no token needed as of 2026-07-15).
  E4B loads at ~7–9 GB in 4-bit and fits a 12 GB card. `gemma-4-12B-it` (~24 GB) is tighter —
  set `MEDISCAN_HF_MODEL_ID=google/gemma-4-12B-it` only if you have headroom.

## 1. Confirm vision works (Ollama path — no HF download needed)

```bash
python test_vision.py                    # uses samples/sample_prescription.png
```
Expect the model to read back the medication names. (Verified: 4/4 on the sample.)

## 2. Run the app

```bash
python app.py                            # UI defaults to the Ollama backend
MEDISCAN_BACKEND=hf python app.py        # local HF Transformers Gemma 4 instead
```
Open the printed URL, upload an image, pick a language + backend, click **Explain this**.
Press ▶ on **🔊 Listen to the summary** to hear the plain-language summary read aloud.

## 3. Listen to the summary (offline audio)

MediScan can read the plain-language summary aloud, **fully offline**, in the language
you selected — via the `espeak-ng` system voice (robotic but clear, no internet, no
cloud TTS). Install the system package once (**this is the only manual step — not
auto-run**):

```bash
sudo apt install espeak-ng        # Debian/Ubuntu; or your distro's equivalent
```

- **English** — works out of the box once `espeak-ng` is installed. ✅ verified.
- **Yoruba** — **no offline voice is available** for it on this engine (`espeak-ng`
  1.52 has no Yoruba, and Piper has no Yoruba voice either). MediScan **falls back
  gracefully**: the audio player is hidden and a short note appears — the text
  results are never affected. If an offline Yoruba `espeak-ng` voice becomes
  available, set `MEDISCAN_TTS_YO_VOICE=yo` and it lights up automatically.
- If `espeak-ng` isn't installed, audio is simply disabled with a one-line hint; the
  rest of the app works normally.

TTS is a **system binary** (no PyPI package), invoked via subprocess — so it works
regardless of which virtualenv runs the app. Speed/voice are tunable via
`MEDISCAN_TTS_WPM`, `MEDISCAN_TTS_EN_VOICE`, `MEDISCAN_TTS_YO_VOICE`.

---

## Project structure

```
mediscan/
├── app.py             # Light Gradio UI + Ask (Q&A) / Daily plan / Save-as-PDF features
├── model_backend.py   # swappable backends (HF / Ollama / Google) + safe JSON parsing
├── tts.py             # offline text-to-speech (espeak-ng) for the summary + fallback
├── prompts.py         # medical system prompt + strict-JSON shape + EN/Yoruba
├── fonts/             # bundled Inter TTFs (Regular/SemiBold/Bold) — served offline, no CDN
├── test_vision.py     # quick vision smoke-test against Ollama
├── requirements.txt
├── README.md
└── samples/           # prescription/lab images (+ a synthetic sample for testing)
```

## Fonts (offline, bundled)

The UI font is **Inter**, bundled in **`fonts/`** as three static TrueType files:
`Inter-Regular.ttf` (400), `Inter-SemiBold.ttf` (600), `Inter-Bold.ttf` (700).
They are served by Gradio via `allowed_paths=[fonts_dir]` and referenced from a local
`@font-face` (`/gradio_api/file=…`) — **no Google Fonts / CDN**, so it works fully offline.
Inter renders Yorùbá diacritics (ọ ẹ ṣ, combining tone marks) in both the UI and the PDF.

If you clone the repo and the fonts are missing, drop the three `Inter-*.ttf` files into
`fonts/`. (They were generated once from the official Inter variable font.)

`Save as PDF` uses **fpdf2** (added to `requirements.txt`) and embeds `Inter-Regular.ttf` /
`Inter-Bold.ttf` so the PDF is Unicode-safe (Yorùbá included). No online service is used.

## Design notes

- **Image goes _before_ the text instruction** in every backend — Gemma 4 works best that way.
- **No native tool/function-calling** — `reminders` come back inside the JSON (Ollama's tool
  API is buggy with Gemma 4).
- **VRAM:** bitsandbytes leaves Gemma 4's large embedding tables in bf16, so E4B is ~7–9 GB
  4-bit (not the ~5 GB a GGUF suggests) — it fits 12 GB, but validate before relying on 12B.
- `parse_json_safely()` handles fenced/partial/non-JSON output so the UI never crashes.
- The medical prompt in `prompts.py` is a **v0 placeholder** — intended to be tuned.

_Screenshots: TODO (add demo GIF/PNG here)._
