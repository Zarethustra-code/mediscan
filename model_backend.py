"""
model_backend.py — swappable model-backend abstraction for MediScan.

The Gradio app talks to exactly ONE interface:
    ModelBackend.generate(image, system_prompt, user_instruction) -> str   (raw text)
and parses that text with parse_json_safely().

Pick the backend at runtime:   MEDISCAN_BACKEND = hf | ollama | google   (default: hf)
Per-backend config (env):
    MEDISCAN_HF_MODEL_ID    (default google/gemma-4-E4B-it)   MEDISCAN_HF_LOAD_4BIT ("1"/"0")
    MEDISCAN_OLLAMA_MODEL   (default gemma4:12b)              MEDISCAN_OLLAMA_URL
    MEDISCAN_GOOGLE_MODEL   (default gemini-2.5-flash)        GOOGLE_API_KEY

Adapters:
  (a) HuggingFaceBackend  — REAL local 4-bit Gemma 4 (transformers). Primary per spec.
  (b) OllamaBackend       — REAL local Ollama /v1 (offline). Verified working with gemma4:12b.
  (c) GoogleGeminiBackend — STUB with the correct request shapes + TODOs.

Design decisions verified against the transformers `gemma4` docs + live config.json
(via an adversarial research pass). See inline notes marked VERIFY / NOTE.
"""
from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

import requests


class BackendError(RuntimeError):
    """Raised when a backend cannot produce a result (load / network / HTTP / parse)."""


# --------------------------------------------------------------------------- #
# Shared image helpers: normalise any Gradio input to bytes / PIL / data-URI  #
# --------------------------------------------------------------------------- #
def _sniff_mime(raw: bytes) -> Optional[str]:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def _image_to_bytes(image: Any) -> Tuple[bytes, str]:
    """Return (raw_bytes, mime) for a PIL image, numpy array, filepath, or bytes."""
    if isinstance(image, (str, os.PathLike)):
        path = os.fspath(image)
        with open(path, "rb") as fh:
            raw = fh.read()
        return raw, (mimetypes.guess_type(path)[0] or _sniff_mime(raw) or "image/png")
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
        return raw, (_sniff_mime(raw) or "image/png")

    try:
        from PIL import Image as _PILImage
    except ImportError:
        _PILImage = None
    if _PILImage is not None and isinstance(image, _PILImage.Image):
        fmt = (image.format or "PNG").upper()
        save_fmt = fmt if fmt in {"JPEG", "PNG", "WEBP"} else "PNG"
        img = (image.convert("RGB")
               if (save_fmt == "JPEG" and image.mode in ("RGBA", "P", "LA")) else image)
        buf = io.BytesIO()
        img.save(buf, format=save_fmt)
        return buf.getvalue(), ("image/jpeg" if save_fmt == "JPEG" else f"image/{save_fmt.lower()}")

    try:
        import numpy as _np
    except ImportError:
        _np = None
    if _np is not None and isinstance(image, _np.ndarray):
        if _PILImage is None:
            raise BackendError("Pillow is required to encode numpy-array images.")
        buf = io.BytesIO()
        _PILImage.fromarray(image.astype("uint8")).save(buf, format="PNG")
        return buf.getvalue(), "image/png"

    raise TypeError(f"Unsupported image type {type(image)!r}.")


def _image_to_pil(image: Any) -> Any:
    """RGB PIL.Image for any supported input (used by the HuggingFace backend)."""
    from PIL import Image as _PILImage
    if isinstance(image, _PILImage.Image):
        return image.convert("RGB")
    raw, _ = _image_to_bytes(image)
    return _PILImage.open(io.BytesIO(raw)).convert("RGB")


def _image_to_data_uri(image: Any) -> str:
    """RFC-2397 data: URI (used by the OpenAI/Ollama vision content format)."""
    raw, mime = _image_to_bytes(image)
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


# --------------------------------------------------------------------------- #
# Safe JSON parsing of model output (models sometimes wrap JSON in fences)     #
# --------------------------------------------------------------------------- #
def parse_json_safely(text: str) -> dict:
    """
    Best-effort extraction of the {items,warnings,plain_summary,reminders} object.
    Always returns a dict with those keys plus _ok (bool) and _raw (original text).
    On failure, the raw text is surfaced in plain_summary and _ok is False.
    """
    def _normalise(obj: dict) -> dict:
        return {
            "items": obj.get("items") or [],
            "warnings": obj.get("warnings") or [],
            "plain_summary": obj.get("plain_summary") or "",
            "reminders": obj.get("reminders") or [],
            "_ok": True,
            "_raw": text,
        }

    if not text or not text.strip():
        return {"items": [], "warnings": [], "plain_summary": "",
                "reminders": [], "_ok": False, "_raw": text or ""}

    try:
        return _normalise(json.loads(text))
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return _normalise(json.loads(fenced.group(1)))
        except Exception:
            pass

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return _normalise(json.loads(text[start:end + 1]))
        except Exception:
            pass

    return {"items": [], "warnings": [], "plain_summary": text.strip(),
            "reminders": [], "_ok": False, "_raw": text}


# --------------------------------------------------------------------------- #
# The single interface every backend implements                               #
# --------------------------------------------------------------------------- #
class ModelBackend(ABC):
    model_id: str

    @abstractmethod
    def generate(self, image: Any, system_prompt: str, user_instruction: str) -> str:
        """Run one inference; return raw text. Raise BackendError on failure."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# (a) HuggingFace — REAL local 4-bit Gemma 4 (primary per spec)               #
# --------------------------------------------------------------------------- #
class HuggingFaceBackend(ModelBackend):
    """
    Local transformers Gemma 4 (E4B-it / 12B-it), loaded 4-bit NF4 by default.

    VRAM NOTE: bitsandbytes only quantizes nn.Linear; Gemma 4's large embedding
    tables (Per-Layer-Embeddings + 262k-vocab token embeddings) stay in bf16, so
    the real E4B footprint is ~7-9 GB of weights (NOT the ~5 GB a GGUF suggests).
    Still fits ~11.6 GB free for batch=1 single-image inference; the 12B path is
    materially tighter — validate before relying on it.

    The (model, processor) pair loads lazily on the first generate() and is cached
    — keep ONE app-wide instance. google/gemma-4-* is OPEN (no token needed as of
    2026-07-15); if that ever changes, run `hf auth login` / set HF_TOKEN.
    """

    def __init__(self, model_id: Optional[str] = None, load_in_4bit: Optional[bool] = None):
        self.model_id = model_id or os.getenv("MEDISCAN_HF_MODEL_ID", "google/gemma-4-E4B-it")
        if load_in_4bit is None:
            load_in_4bit = os.getenv("MEDISCAN_HF_LOAD_4BIT", "1").lower() in ("1", "true", "yes")
        self.load_in_4bit = load_in_4bit
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> Tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        if not self.model_id:
            raise BackendError("HuggingFaceBackend: no model id (set MEDISCAN_HF_MODEL_ID).")
        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig
            # image+text path -> AutoModelForImageTextToText (per transformers gemma4
            # docs); both aliases resolve to Gemma4ForConditionalGeneration.
            try:
                from transformers import AutoModelForImageTextToText as _AutoVLM
            except ImportError:
                try:
                    from transformers import AutoModelForMultimodalLM as _AutoVLM
                except ImportError:
                    from transformers import Gemma4ForConditionalGeneration as _AutoVLM

            load_kwargs: dict = {"dtype": "auto", "device_map": "auto",
                                 "attn_implementation": "sdpa"}
            if self.load_in_4bit:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    # VERIFY these names against print(model); bnb ignores unknown
                    # names silently (would leave the vision/audio front-end in 4-bit).
                    llm_int8_skip_modules=["lm_head", "multi_modal_projector",
                                           "vision_tower", "audio_tower"],
                )
            self._processor = AutoProcessor.from_pretrained(self.model_id, padding_side="left")
            self._model = _AutoVLM.from_pretrained(self.model_id, **load_kwargs)
            self._model.eval()
        except Exception as exc:  # ImportError / OSError / OOM / ...
            raise BackendError(f"HuggingFaceBackend failed to load {self.model_id!r}: {exc}") from exc
        return self._model, self._processor

    def generate(self, image: Any, system_prompt: str, user_instruction: str) -> str:
        import torch
        model, processor = self._ensure_loaded()
        pil = _image_to_pil(image)  # RGB; Gemma resizes internally, no ImageNet norm
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": pil},           # IMAGE BEFORE TEXT
                {"type": "text", "text": user_instruction},
            ],
        })
        try:
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            ).to(model.device)
            input_len = inputs["input_ids"].shape[-1]
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=768, do_sample=False)
            return processor.decode(output[0][input_len:], skip_special_tokens=True)  # NEW tokens
        except Exception as exc:
            raise BackendError(f"HuggingFaceBackend inference failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# (b) Ollama — REAL local /v1 backend (offline fallback; verified working)    #
# --------------------------------------------------------------------------- #
class OllamaBackend(ModelBackend):
    """
    Talks to a local Ollama server via its OpenAI-compatible Chat Completions
    endpoint: POST {base_url}/v1/chat/completions. The image is sent as a data:
    URI in the user message content, placed BEFORE the text instruction. The
    configured model must be a vision-capable model already pulled into Ollama
    (verified: gemma4:12b reports the `vision` capability and reads images).
    """

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None,
                 timeout: float = 300.0):
        self.model_id = model or os.getenv("MEDISCAN_OLLAMA_MODEL", "gemma4:12b")
        base = (base_url or os.getenv("MEDISCAN_OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.base_url = base
        self.endpoint = f"{base}/v1/chat/completions"
        self.timeout = timeout

    def generate(self, image: Any, system_prompt: str, user_instruction: str) -> str:
        data_uri = _image_to_data_uri(image)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},  # image FIRST
                {"type": "text", "text": user_instruction},
            ],
        })
        payload = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            # temperature 0 (greedy) sends Gemma 4 into a repetition loop on
            # Yoruba output (…"unununun"…), producing invalid JSON. A small
            # temperature breaks the loop while staying faithful. Verified valid
            # JSON across English + Yoruba runs.
            "temperature": 0.4,
            # Gemma 4 is a THINKING model: on harder prompts (e.g. Yoruba output) it
            # puts everything in a `reasoning` channel and returns EMPTY content.
            # "none" disables thinking so it emits the JSON answer directly.
            # (Verified: think=false / reasoning_effort=low do NOT work here; "none" does.)
            "reasoning_effort": "none",
            # "response_format": {"type": "json_object"},  # uncomment to force JSON
        }
        try:
            resp = requests.post(self.endpoint, json=payload, timeout=self.timeout)
        except requests.exceptions.ConnectionError as exc:
            raise BackendError(
                f"Could not connect to Ollama at {self.endpoint}. "
                "Is `ollama serve` running and the port reachable?"
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise BackendError(
                f"Ollama request timed out after {self.timeout}s at {self.endpoint}."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise BackendError(f"Ollama request failed: {exc}") from exc

        if resp.status_code != 200:
            hint = ""
            if "not found" in (resp.text or "").lower():
                hint = f"  (Is '{self.model_id}' pulled? try: ollama pull {self.model_id})"
            raise BackendError(
                f"Ollama returned HTTP {resp.status_code} from {self.endpoint}: "
                f"{(resp.text or '')[:400]}{hint}"
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise BackendError(f"Ollama returned non-JSON body: {(resp.text or '')[:400]}") from exc
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"Unexpected Ollama response schema: {str(data)[:400]}") from exc


# --------------------------------------------------------------------------- #
# (c) Google AI Studio / Gemini — STUB (correct request shapes + TODOs)       #
# --------------------------------------------------------------------------- #
class GoogleGeminiBackend(ModelBackend):
    """
    Google AI Studio / Gemini backend — NOT YET IMPLEMENTED (stub).

    generate() raises NotImplementedError. The two request shapes below are the
    correct ones for sending an image + text with a GOOGLE_API_KEY; pick one,
    fill the TODOs, and delete the raise.

    Docs (as of 2026-07-15):
      Image understanding: https://ai.google.dev/gemini-api/docs/generate-content/image-understanding
      API reference:       https://ai.google.dev/api/generate-content

    ----------------------------------------------------------------------- #
    OPTION 1 — google-genai SDK  (pip install google-genai)
    ----------------------------------------------------------------------- #
        from google import genai
        from google.genai import types
        if self._client is None:
            self._client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        raw, mime = _image_to_bytes(image)
        response = self._client.models.generate_content(
            model=self.model_id,                                   # e.g. "gemini-2.5-flash"
            contents=[
                types.Part.from_bytes(data=raw, mime_type=mime),   # image FIRST
                user_instruction,                                  # then text
            ],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                # response_mime_type="application/json",
            ),
        )
        return response.text

    ----------------------------------------------------------------------- #
    OPTION 2 — REST generateContent  (requests, already imported)
    ----------------------------------------------------------------------- #
        raw, mime = _image_to_bytes(image)
        b64 = base64.b64encode(raw).decode("ascii")
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model_id}:generateContent")
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [
                {"inline_data": {"mime_type": mime, "data": b64}},  # image FIRST
                {"text": user_instruction},                        # then text
            ]}],
            "generationConfig": {"temperature": 0},                # + "responseMimeType"
        }
        resp = requests.post(url, headers={"x-goog-api-key": os.environ["GOOGLE_API_KEY"],
                             "Content-Type": "application/json"}, json=body, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    ----------------------------------------------------------------------- #
    """

    def __init__(self, model: Optional[str] = None, timeout: float = 120.0):
        self.model_id = model or os.getenv("MEDISCAN_GOOGLE_MODEL", "gemini-2.5-flash")
        self.timeout = timeout
        self._api_key = os.getenv("GOOGLE_API_KEY")
        self._client: Any = None  # lazily-built google-genai client (OPTION 1)

    def generate(self, image: Any, system_prompt: str, user_instruction: str) -> str:
        # TODO(google): implement via OPTION 1 or OPTION 2 in the class docstring.
        # TODO(google): require self._api_key (GOOGLE_API_KEY); raise BackendError if missing.
        # TODO(google): map connection / HTTP / parse failures to BackendError.
        raise NotImplementedError(
            "GoogleGeminiBackend is a stub. See the class docstring for the exact "
            "google-genai SDK and REST generateContent request shapes, then implement generate()."
        )


# --------------------------------------------------------------------------- #
# Factory                                                                     #
# --------------------------------------------------------------------------- #
_BACKENDS = {
    "hf": HuggingFaceBackend,
    "ollama": OllamaBackend,
    "google": GoogleGeminiBackend,
}


def get_backend(name: Optional[str] = None, **kwargs: Any) -> ModelBackend:
    """
    Return a ModelBackend selected by `name` or env MEDISCAN_BACKEND (default hf).
    Extra kwargs are forwarded to the adapter, e.g.
        get_backend("ollama", model="gemma4:12b")
    """
    key = (name or os.getenv("MEDISCAN_BACKEND", "hf")).strip().lower()
    try:
        cls = _BACKENDS[key]
    except KeyError:
        raise ValueError(f"Unknown MEDISCAN_BACKEND={key!r}; choose one of {sorted(_BACKENDS)}.")
    return cls(**kwargs)


__all__ = ["ModelBackend", "HuggingFaceBackend", "OllamaBackend", "GoogleGeminiBackend",
           "BackendError", "get_backend", "parse_json_safely"]


if __name__ == "__main__":
    # Manual check: MEDISCAN_BACKEND=ollama python model_backend.py samples/sample_prescription.png
    import sys
    from prompts import system_prompt, user_instruction

    img = sys.argv[1] if len(sys.argv) > 1 else "samples/sample_prescription.png"
    backend = get_backend()
    print(f"backend={type(backend).__name__} model={backend.model_id}")
    raw = backend.generate(img, system_prompt("English"), user_instruction("English"))
    print("----- RAW -----")
    print(raw)
    print("----- PARSED -----")
    print(json.dumps(parse_json_safely(raw), indent=2, ensure_ascii=False))
