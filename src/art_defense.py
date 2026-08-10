"""
Adversarial-robustness-toolbox (ART) based preprocessing defenses.

These defenses don't require a target model: they simply "clean" an image
before it is sent to OCR/LLM pipelines, which also happens to strip out a lot
of the high-frequency noise adversarial perturbations rely on.
"""
import base64
import re
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError
from art.defences.preprocessor import FeatureSqueezing, JpegCompression, SpatialSmoothing

_MAX_B64_LEN = 50_000_000
_MAX_IMAGE_DIM = 4096
_BLOCKED_PREFIXES = (b"GIF8", b"<svg", b"<!DOCTYPE", b"%PDF")


def _safe_b64decode(b64_string: str) -> bytes:
    cleaned = "".join(b64_string.split())
    if len(cleaned) > _MAX_B64_LEN:
        raise ValueError("base64 input too large")
    if not re.fullmatch(r"[A-Za-z0-9+/=]*", cleaned):
        raise ValueError("invalid base64 characters")
    padding = len(cleaned) % 4
    if padding:
        cleaned += "=" * (4 - padding)
    return base64.b64decode(cleaned, validate=True)


def _b64_to_array(b64_string: str) -> tuple[np.ndarray, str, str]:
    try:
        image_data = _safe_b64decode(b64_string)
    except Exception as e:
        raise ValueError(f"invalid base64 input: {e}") from e

    for prefix in _BLOCKED_PREFIXES:
        if image_data.startswith(prefix):
            raise ValueError("unsupported image format")

    try:
        img = Image.open(BytesIO(image_data))
    except UnidentifiedImageError as e:
        raise ValueError(f"cannot identify image: {e}") from e

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    if max(img.size) > _MAX_IMAGE_DIM:
        raise ValueError(f"image dimension exceeds {_MAX_IMAGE_DIM}px")

    arr = np.array(img).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    return arr[np.newaxis, ...], img.format or "PNG", img.mode


def _array_to_b64(arr: np.ndarray, fmt: str, mode: str) -> str:
    arr = np.clip(arr[0], 0, 255).astype(np.uint8)
    if mode == "L":
        arr = arr[..., 0]
    img = Image.fromarray(arr, mode=mode)
    buffer = BytesIO()
    img.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def jpeg_compression(b64_string: str, quality: int = 50) -> str:
    arr, fmt, mode = _b64_to_array(b64_string)
    defense = JpegCompression(clip_values=(0, 255), quality=quality, channels_first=False)
    arr_defended, _ = defense(arr)
    return _array_to_b64(arr_defended, fmt, mode)


def bit_depth_reduction(b64_string: str, bit_depth: int = 4) -> str:
    arr, fmt, mode = _b64_to_array(b64_string)
    defense = FeatureSqueezing(clip_values=(0, 255), bit_depth=bit_depth, apply_fit=True, apply_predict=True)
    arr_defended, _ = defense(arr)
    return _array_to_b64(arr_defended, fmt, mode)


def median_smoothing(b64_string: str, window_size: int = 3) -> str:
    arr, fmt, mode = _b64_to_array(b64_string)
    defense = SpatialSmoothing(window_size=window_size, clip_values=(0, 255), channels_first=False)
    arr_defended, _ = defense(arr)
    return _array_to_b64(arr_defended, fmt, mode)


def gaussian_smoothing(b64_string: str, sigma: float = 1.0) -> str:
    from scipy.ndimage import gaussian_filter
    arr, fmt, mode = _b64_to_array(b64_string)
    arr_defended = gaussian_filter(arr, sigma=(0, sigma, sigma, 0))
    return _array_to_b64(arr_defended, fmt, mode)


def randomization(
    b64_string: str,
    resize_range: float = 1.1,
    padded_size: int | None = None,
) -> str:
    """Randomization defense (Xie et al., ICLR 2018).

    Apply two randomization layers at inference time:
    1. Random Resize: resize the image to a random size within [W, W*range) x [H, H*range).
    2. Random Padding: pad the resized image to a fixed larger size with a random
       distribution of padding across the four sides.

    Args:
        b64_string: base64-encoded image.
        resize_range: multiplicative factor for the random resize upper bound.
            For Inception-ResNet (299px input), 1.1 → range [299, 329) is close
            to the paper's [299, 331).
        padded_size: fixed size to pad back to. If None, uses
            ceil(max(H, W) * resize_range).
    """
    arr, fmt, mode = _b64_to_array(b64_string)
    _, h, w, _ = arr.shape

    rs = np.random.RandomState()

    # Step 1: random resize
    new_w = rs.randint(w, int(np.ceil(w * resize_range)) + 1)
    new_h = rs.randint(h, int(np.ceil(h * resize_range)) + 1)
    arr_resized = np.stack([
        np.array(Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR))
        for img in arr[0].astype(np.uint8)
    ])[np.newaxis, ...]

    # Step 2: random padding to a fixed size
    if padded_size is None:
        padded_size = int(np.ceil(max(h, w) * resize_range))

    pad_w = padded_size - new_w
    pad_h = padded_size - new_h

    left = rs.randint(0, pad_w + 1) if pad_w > 0 else 0
    right = pad_w - left
    top = rs.randint(0, pad_h + 1) if pad_h > 0 else 0
    bottom = pad_h - top

    arr_padded = np.pad(
        arr_resized,
        pad_width=((0, 0), (top, bottom), (left, right), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    return _array_to_b64(arr_padded, fmt, mode)


def apply_art_defenses(
    b64_string: str,
    jpeg_quality: int | None = 75,
    bit_depth: int | None = 3,
    median_window: int | None = 2,
    gaussian_sigma: float | None = None,
    randomization_resize_range: float | None = 1.1,
    randomization_padded_size: int | None = None,
) -> str:
    result = b64_string
    if randomization_resize_range is not None:
        result = randomization(
            result,
            resize_range=randomization_resize_range,
            padded_size=randomization_padded_size,
        )
    if jpeg_quality is not None:
        result = jpeg_compression(result, quality=jpeg_quality)
    if bit_depth is not None:
        result = bit_depth_reduction(result, bit_depth=bit_depth)
    if median_window is not None:
        result = median_smoothing(result, window_size=median_window)
    if gaussian_sigma is not None:
        result = gaussian_smoothing(result, sigma=gaussian_sigma)
    return result
