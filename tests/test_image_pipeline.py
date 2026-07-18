"""OCR/vision input pipeline: normalising any Gradio image input to bytes / PIL /
data-URI, and failing cleanly on empty, invalid, or unsupported inputs."""
import io

import numpy as np
import pytest
from PIL import Image

from model_backend import (
    BackendError,
    _image_to_bytes,
    _image_to_data_uri,
    _image_to_pil,
    _sniff_mime,
)


def test_pil_image_to_bytes_roundtrips(sample_pil):
    raw, mime = _image_to_bytes(sample_pil)
    assert isinstance(raw, bytes) and len(raw) > 0
    assert mime.startswith("image/")
    # bytes must decode back to an image
    Image.open(io.BytesIO(raw)).verify()


def test_filepath_input(sample_image_path):
    raw, mime = _image_to_bytes(sample_image_path)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert mime == "image/png"


def test_numpy_array_input():
    arr = np.zeros((10, 10, 3), dtype="uint8")
    raw, mime = _image_to_bytes(arr)
    assert mime == "image/png"
    Image.open(io.BytesIO(raw)).verify()


def test_raw_bytes_passthrough(png_bytes):
    raw, mime = _image_to_bytes(png_bytes)
    assert raw == png_bytes
    assert mime == "image/png"


def test_sniff_mime_png_jpeg(png_bytes):
    assert _sniff_mime(png_bytes) == "image/png"
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="JPEG")
    assert _sniff_mime(buf.getvalue()) == "image/jpeg"


def test_data_uri_format(sample_pil):
    uri = _image_to_data_uri(sample_pil)
    assert uri.startswith("data:image/")
    assert ";base64," in uri


def test_pil_conversion_to_rgb(sample_image_path):
    pil = _image_to_pil(sample_image_path)
    assert pil.mode == "RGB"


def test_unsupported_type_raises_typeerror():
    with pytest.raises((TypeError, BackendError)):
        _image_to_bytes(12345)


def test_corrupted_image_bytes_raise_on_decode():
    # Random bytes are not a valid image; _image_to_pil must raise (never silently
    # hand garbage to the model), and the app layer catches it.
    with pytest.raises(Exception):
        _image_to_pil(b"not-a-real-image-at-all")


def test_empty_bytes_do_not_crash_sniffer():
    assert _sniff_mime(b"") is None
