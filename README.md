# 🩺 MediScan — understand your prescription, on your own device

**Upload a photo of a prescription or lab report → get a calm, plain-language explanation
you can read _or hear_, in English or Yorùbá.** MediScan runs **Gemma 4 locally** (Ollama or
HuggingFace) — no cloud, no account, nothing leaves the machine.

Built for the **Google Gemma 4 Hackathon**.

> ⚠️ **MediScan helps you _understand_ a prescription or lab result. It is NOT a substitute
> for a licensed doctor or pharmacist.** It never diagnoses, never prescribes, and never tells
> you to start, stop, or change a dose. Always confirm with a qualified professional. **Not for
> emergencies.**

---

## The problem, and why it matters

Billions of people are handed a prescription or a lab printout they can't fully read:
handwriting, abbreviations (`1 tab TID p.c.`), drug names, and lab values like `HbA1c 8.4%
(ref 4–6)` that mean nothing without context. The consequences are real — missed doses, doubled
doses, ignored abnormal results, dangerous drug combinations. The people most affected often
have **low literacy, limited English, or poor eyesight**, and **little or no internet** — exactly
the situations where a cloud medical app fails them.

MediScan targets that gap: a tool that works **fully offline on a modest laptop**, explains the
document in **the user's own language**, can **read the explanation aloud**, and is **honest about
its limits** — pointing people back to a professional instead of pretending to be one.

---

## What it does

1. **Reads the image** with Gemma 4's native vision — medications (name, dose, instructions) and
   lab tests (value + reference range).
2. **Explains it in plain language** — English or **Yorùbá**.
3. **Flags things worth checking** — abnormal lab values, "do-not-exceed" notes, well-known drug
   interactions, and an always-on "confirm with a professional" reminder.
4. **Builds a daily plan** — a Morning / Afternoon / Night organiser **derived deterministically
   in Python** (see the safety note below).
5. **Reads the summary aloud** — offline text-to-speech for users who can't easily read.
6. **💬 Ask** free-text follow-up questions about the document, with a hard emergency guardrail.
7. **📄 Save as PDF / Share as text** — a clean one-page offline export.

The UI is a calm, mobile-friendly single-column light layout using the **Inter** font, **bundled
locally** (no Google Fonts / CDN — fully offline).

---

## How Gemma powers the solution

MediScan is built on a clear division of labour: **Gemma does the reasoning; Python does the
deterministic, safety-critical bookkeeping.** This is deliberate — you never want a language model
_guessing_ when a wrong guess could mislead a patient.

| Job | Owner | Why |
|---|---|---|
| Read the photo (OCR + layout understanding) | **Gemma 4 (vision)** | Handwriting/print, mixed layouts — needs real multimodal reasoning |
| Tell a prescription from a lab report | **Gemma 4** | Judgement call from visual + textual cues |
| Extract meds (name / dose / instructions) & lab values | **Gemma 4** | Semantic extraction, not regex |
| Explain in plain language, in the chosen language | **Gemma 4** | Generation + translation in one pass |
| Spot drug interactions & abnormal lab values | **Gemma 4** | Medical world-knowledge |
| Answer follow-up questions (💬 Ask) | **Gemma 4** | Open-ended, grounded in the document |
| **Validate & sanitise the model's JSON** | Python (`schema.py`) | Never trust raw LLM output in the UI |
| **Build the dosing schedule** | Python (`app.py`) | Must be exact & rule-based — see below |
| **Emergency detection** | Python (`safety.py`) | A red-flag response must be guaranteed, not generated |
| Offline speech, PDF/TXT, rendering | Python | Pure mechanics |

Gemma is asked for **strict JSON** with a fixed contract (`items / warnings / plain_summary /
reminders`); `model_backend.parse_json_safely()` extracts it (even from fenced or slightly-broken
output) and `schema.validate_result()` coerces it into a typed, length-capped, control-char-free
structure before anything is shown.

### A note on schedule safety

A naïve app maps "twice a day" → morning + evening. **MediScan does not.** Assigning a *time of
day* that the prescription never stated could tell someone to take a dose at the wrong time. So the
scheduler assigns a slot **only when a time is explicitly written** ("in the morning", "at bedtime",
"8am"). Otherwise the medicine is listed under **"Time not specified — follow your doctor's
prescribed time"**, with its frequency shown but no invented slot. The plan always carries the
disclaimer: *"This schedule is for organization only and does not replace medical advice."*

---

## Architecture

```mermaid
flowchart TD
    A[📷 Prescription / lab photo] --> B[Gradio UI · app.py]
    B --> C{Model backend<br/>model_backend.py}
    C -->|MEDISCAN_BACKEND=ollama| D[Ollama /v1 · Gemma 4<br/>local, offline]
    C -->|MEDISCAN_BACKEND=hf| E[HuggingFace Transformers<br/>Gemma 4 · 4-bit · local GPU]
    D --> F[Raw text]
    E --> F[Raw text]
    F --> G[parse_json_safely · model_backend.py]
    G --> H[validate_result · schema.py<br/>pydantic v2, sanitised]
    H --> I[Render cards · app.py]
    H --> J[Daily plan · Python rules]
    H --> K[PDF / TXT export · fpdf2]
    I --> L[🔊 Offline TTS · tts.py · espeak-ng]
    I --> M[💬 Ask ─▶ safety.py emergency gate ─▶ Gemma]
```

**Text flow:** photo → Gemma (via Ollama or HF) → raw text → safe JSON parse → pydantic validation
→ rendered cards + Python-built daily plan + offline audio + PDF/TXT. The **💬 Ask** path runs every
question through a deterministic emergency gate *before* it can reach the model.

---

## Technology stack

- **Model:** Gemma 4 (multimodal), served **locally** via **Ollama** or **HuggingFace Transformers**
- **UI:** Gradio 6 (single-column light theme, bundled Inter font — no CDN)
- **Validation:** Pydantic v2 (`schema.py`)
- **Export:** fpdf2 (Unicode/Yorùbá-safe PDF), plain text
- **Speech:** `espeak-ng` system binary via subprocess (offline)
- **Tests:** pytest (offline, model-free)

---

## Project structure

```
mediscan/
├── app.py             # Gradio UI · rendering · daily plan · Ask · PDF/TXT · privacy cleanup
├── model_backend.py   # swappable Gemma backends (Ollama / HF) + safe JSON parse
├── schema.py          # pydantic validation/sanitisation of the model's JSON  ← new
├── safety.py          # deterministic emergency detection for the Ask feature  ← new
├── prompts.py         # medical system prompt + strict-JSON shape + EN/Yorùbá
├── tts.py             # offline text-to-speech (espeak-ng) + graceful fallback
├── fonts/             # bundled Inter TTFs — served offline, no CDN
├── samples/           # a synthetic sample prescription for testing
├── tests/             # offline pytest suite (86 tests)                         ← new
├── test_vision.py     # manual Ollama vision smoke-test
├── requirements.txt
└── README.md
```

---

## Installation

MediScan runs on Linux with either an **NVIDIA GPU** (HuggingFace path) or **CPU + Ollama**.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> **PyTorch note (HF backend only):** `torch` is intentionally **not** in `requirements.txt` —
> install the CUDA build yourself from <https://pytorch.org> so pip can't swap in a CPU/mismatched
> wheel. Pin it when installing the rest:
> `printf 'torch==2.12.1\n' > /tmp/c.txt && pip install -c /tmp/c.txt -r requirements.txt`.
> The Ollama path needs no torch at all.

### Get a Gemma 4 model

- **Ollama (fastest, recommended for the demo):** `ollama pull gemma4:12b`
- **HuggingFace (local GPU):** auto-downloads `google/gemma-4-E4B-it` on first run; loads at
  ~7–9 GB in 4-bit and fits a 12 GB card. Set `MEDISCAN_HF_MODEL_ID=google/gemma-4-12B-it` only
  if you have headroom.

### (Optional) enable offline audio

```bash
sudo apt install espeak-ng     # Debian/Ubuntu; the only manual system step
```

English speech works out of the box. **Yorùbá has no offline voice** on this engine, so MediScan
hides the player and shows a short note (see *Known limitations*).

---

## Running locally

```bash
# Recommended: Ollama backend (offline, no GPU download)
python app.py

# Or the local HuggingFace Transformers path
MEDISCAN_BACKEND=hf python app.py
```

Open the printed URL, upload a photo, choose a language, and tap **Explain this**.

Configuration (all optional):

| Env var | Default | Purpose |
|---|---|---|
| `MEDISCAN_BACKEND` | `ollama` | `ollama` or `hf` |
| `MEDISCAN_OLLAMA_MODEL` | `gemma4:12b` | Ollama model tag |
| `MEDISCAN_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `MEDISCAN_HF_MODEL_ID` | `google/gemma-4-E4B-it` | HF repo |
| `MEDISCAN_HF_LOAD_4BIT` | `1` | 4-bit NF4 quantisation |
| `MEDISCAN_FILE_TTL` | `3600` | Seconds before generated PDFs/TXTs are pruned |
| `MEDISCAN_HOST` / `MEDISCAN_PORT` | `127.0.0.1` / `7860` | Server bind |

### Confirm vision works (quick smoke-test)

```bash
python test_vision.py            # reads samples/sample_prescription.png via Ollama
```

### Run the tests

```bash
pytest                           # 86 offline tests, no model/network required (~1s)
```

The suite covers the JSON parser, schema validation, the daily-schedule safety rules, emergency
detection, prompt/translation formatting, the image pipeline (empty / invalid / corrupted inputs),
PDF & text export, and the full analyze/ask pipeline with a faked backend.

---

## Demo flow (what to show the judges)

1. **Upload** `samples/sample_prescription.png` (or a real photo).
2. **OCR + extraction** — Gemma reads the medicines and any lab values.
3. **Explanation** — plain-language summary appears; switch **English ↔ Yorùbá**.
4. **Daily plan** — note that unspecified-time meds go to *"Time not specified"*, not a guessed slot.
5. **Ask** — try "Can I take it with food?" (normal answer) and "I have chest pain" (emergency gate).
6. **Save as PDF** — a clean, shareable one-pager, generated offline.

Every step works without manual fixes, fully offline.

## Screenshots

_Add captured images here for the submission (the app renders live):_

- `docs/screenshot-result.png` — result cards (summary / medicines / daily plan)
- `docs/screenshot-ask.png` — the Ask feature
- `docs/demo.gif` — a short end-to-end capture

> A synthetic test image lives at [`samples/sample_prescription.png`](samples/sample_prescription.png)
> so anyone can reproduce the screenshots.

---

## Privacy

MediScan is **local-first by design**:

- **No cloud, no telemetry** — inference runs on your machine (Ollama or local HF).
- **Nothing sensitive is logged** — patient identifiers are never printed to the console; the model
  is instructed not to echo names/IDs/phone numbers.
- **Generated PDFs/TXTs get unique filenames** and are **pruned automatically** (default: 1 hour).
- **Uploaded photos** are purged from Gradio's cache on a schedule (`delete_cache`).
- **Spoken-summary audio** is cleaned up the same way.
- **Fonts are bundled** — no external font/CDN requests.

---

## Future improvements

- A genuine offline **Yorùbá TTS** voice (e.g. a Piper model) when one becomes available.
- More languages (Hausa, Igbo, Swahili, French, Arabic).
- A curated, on-device **drug-interaction database** to double-check Gemma's interaction warnings.
- Optional **structured-output / JSON-schema decoding** once stable in Ollama for Gemma 4.
- Photo capture directly from a phone camera; multi-page documents.

## Known limitations

- **Not a medical device.** MediScan explains what is written; it does not diagnose, prescribe, or
  replace a professional. Reference ranges and interaction notes come from the model and must be
  confirmed.
- **Extraction quality depends on the photo.** Blurry, skewed, or heavy-handwriting images reduce
  accuracy; the model is told to say when it can't read something rather than guess.
- **Yorùbá audio is unavailable offline** on the tested engine — the player is hidden with a note;
  text results are unaffected.
- **Emergency detection is keyword/phrase-based** (primarily English, with some Yorùbá phrases). It
  is a safety net, not a substitute for calling emergency services.
- **The HuggingFace backend needs a capable GPU;** the Ollama path is the low-resource option.

---

## Design notes

- **Image before text** in every backend — Gemma 4 grounds better that way.
- **Strict JSON in, validated JSON out** — the UI never renders unvalidated model text.
- **Reminders travel inside the JSON**, not via tool/function-calling (that path is currently buggy
  with Gemma 4).
- **Fonts:** Inter (Regular/SemiBold/Bold) is bundled and served via `allowed_paths` from a local
  `@font-face`; it renders Yorùbá diacritics in both the UI and the PDF.
