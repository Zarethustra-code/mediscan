"""
Step 3 smoke-test: prove Gemma 4 can READ an image via Ollama's
OpenAI-compatible API (http://localhost:11434/v1).

Sends a local image + a text instruction (IMAGE FIRST, then text — Gemma 4
works best that way) and prints the model's reply.

Usage:
    python test_vision.py                       # uses samples/sample_prescription.png
    python test_vision.py path/to/image.jpg     # use your own image
    MEDISCAN_MODEL=gemma4:e4b python test_vision.py   # override model

Depends only on `requests` + `pillow` (no openai package needed).
"""
import base64
import mimetypes
import os
import sys
from pathlib import Path

import requests

BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("MEDISCAN_MODEL", "gemma4:12b")
HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE = HERE / "samples" / "sample_prescription.png"


def image_to_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def main() -> int:
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE
    if not image_path.exists():
        print(f"[!] Image not found: {image_path}")
        print("    Drop an image in ./samples/ or pass a path as the first argument.")
        return 2

    print(f"Model : {MODEL}")
    print(f"Image : {image_path}")
    print(f"API   : {BASE_URL}\n")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                # IMAGE FIRST, then the text instruction.
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": image_to_data_uri(image_path)}},
                    {"type": "text",
                     "text": ("Describe exactly what you see in this image. "
                              "If it is a prescription or lab report, list every "
                              "medication or test name and its dosage/values that "
                              "you can read.")},
                ],
            }
        ],
        "temperature": 0.2,
        "stream": False,
    }

    try:
        resp = requests.post(f"{BASE_URL}/chat/completions", json=payload, timeout=300)
    except requests.exceptions.ConnectionError:
        print("[!] Could not reach Ollama at", BASE_URL)
        print("    Is the server running?  Start it with:  ollama serve")
        return 3

    if resp.status_code != 200:
        print(f"[!] HTTP {resp.status_code}: {resp.text[:500]}")
        if "not found" in resp.text.lower():
            print(f"    The model may not be pulled yet:  ollama pull {MODEL}")
        return 4

    data = resp.json()
    reply = data["choices"][0]["message"]["content"]
    print("----- MODEL REPLY -----")
    print(reply)
    print("-----------------------")

    # Crude sanity check: did it actually read the fixture's contents?
    if image_path == DEFAULT_IMAGE:
        hits = [w for w in ("Amoxicillin", "Paracetamol", "Loratadine", "Omeprazole")
                if w.lower() in reply.lower()]
        print(f"\n[vision check] recognised {len(hits)}/4 drug names: {hits}")
        if not hits:
            print("[vision check] WARNING: none of the expected drug names were read back.")
            return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
