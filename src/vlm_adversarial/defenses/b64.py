"""Base64-in / base64-out wrappers for running defenses inside a service.

Input is validated (size, characters, dimensions, blocked formats) before
decoding; the output keeps the input's image format and mode.
"""
from __future__ import annotations

import base64
import re
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from . import preprocess

MAX_B64_LEN = 50_000_000
MAX_IMAGE_DIM = 4096
_BLOCKED_PREFIXES = (b"GIF8", b"<svg", b"<!DOCTYPE", b"%PDF")
_B64_RE = re.compile(r"[A-Za-z0-9+/=]*")


def decode_image(b64_string: str) -> tuple[Image.Image, str]:
    """Validate and decode a base64 image. Returns ``(image, format)``; raises ``ValueError``."""
    cleaned = "".join(b64_string.split())
    if len(cleaned) > MAX_B64_LEN:
        raise ValueError("base64 input too large")
    if not _B64_RE.fullmatch(cleaned):
        raise ValueError("invalid base64 characters")
    cleaned += "=" * (-len(cleaned) % 4)
    try:
        data = base64.b64decode(cleaned, validate=True)
    except Exception as e:
        raise ValueError(f"invalid base64 input: {e}") from e
    if data.startswith(_BLOCKED_PREFIXES):
        raise ValueError("unsupported image format")
    try:
        img = Image.open(BytesIO(data))
    except UnidentifiedImageError as e:
        raise ValueError(f"cannot identify image: {e}") from e
    if max(img.size) > MAX_IMAGE_DIM:
        raise ValueError(f"image dimension exceeds {MAX_IMAGE_DIM}px")
    fmt = img.format or "PNG"
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    return img, fmt


def encode_image(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _wrap(fn):
    def wrapper(b64_string: str, *args, **kwargs) -> str:
        img, fmt = decode_image(b64_string)
        return encode_image(fn(img, *args, **kwargs), fmt)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = f"Base64 version of :func:`vlm_adversarial.defenses.{fn.__name__}`."
    return wrapper


jpeg_compression = _wrap(preprocess.jpeg_compression)
bit_depth_reduction = _wrap(preprocess.bit_depth_reduction)
median_smoothing = _wrap(preprocess.median_smoothing)
gaussian_smoothing = _wrap(preprocess.gaussian_smoothing)
randomization = _wrap(preprocess.randomization)
apply_defenses = _wrap(preprocess.apply_defenses)
