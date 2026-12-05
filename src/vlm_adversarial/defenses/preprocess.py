"""Model-agnostic input-purification defenses on ``PIL`` images.

They don't need the target model: they "clean" an image before it reaches an
OCR / VLM pipeline, stripping much of the high-frequency noise adversarial
perturbations rely on. JPEG, bit-depth and median filtering are backed by the
Adversarial Robustness Toolbox (``pip install vlm-adversarial[defenses]``).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from PIL import Image

Defense = Callable[[Image.Image], Image.Image]


def _to_array(img: Image.Image) -> tuple[np.ndarray, str]:
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    return arr[np.newaxis, ...], img.mode  # (1, H, W, C)


def _from_array(arr: np.ndarray, mode: str) -> Image.Image:
    arr = np.clip(np.rint(arr[0]), 0, 255).astype(np.uint8)
    return Image.fromarray(arr[..., 0] if mode == "L" else arr, mode=mode)


def jpeg_compression(img: Image.Image, quality: int = 50) -> Image.Image:
    from art.defences.preprocessor import JpegCompression

    arr, mode = _to_array(img)
    out, _ = JpegCompression(clip_values=(0, 255), quality=quality, channels_first=False)(arr)
    return _from_array(out, mode)


def bit_depth_reduction(img: Image.Image, bit_depth: int = 4) -> Image.Image:
    from art.defences.preprocessor import FeatureSqueezing

    arr, mode = _to_array(img)
    out, _ = FeatureSqueezing(clip_values=(0, 255), bit_depth=bit_depth)(arr)
    return _from_array(out, mode)


def median_smoothing(img: Image.Image, window_size: int = 3) -> Image.Image:
    from art.defences.preprocessor import SpatialSmoothing

    arr, mode = _to_array(img)
    out, _ = SpatialSmoothing(window_size=window_size, clip_values=(0, 255), channels_first=False)(arr)
    return _from_array(out, mode)


def gaussian_smoothing(img: Image.Image, sigma: float = 1.0) -> Image.Image:
    from scipy.ndimage import gaussian_filter

    arr, mode = _to_array(img)
    return _from_array(gaussian_filter(arr, sigma=(0, sigma, sigma, 0)), mode)


def randomization(
    img: Image.Image,
    resize_range: float = 1.1,
    padded_size: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> Image.Image:
    """Random resize + random zero padding (Xie et al., ICLR 2018).

    1. Resize to a random size in ``[W, ceil(W*resize_range)] x [H, ceil(H*resize_range)]``.
    2. Pad to a fixed ``padded_size`` square (default ``ceil(max(H, W) * resize_range)``)
       with the padding split randomly between the sides.
    """
    rng = np.random.default_rng(rng)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    w, h = img.size
    if padded_size is None:
        padded_size = int(np.ceil(max(h, w) * resize_range))
    new_w = int(rng.integers(w, int(np.ceil(w * resize_range)) + 1))
    new_h = int(rng.integers(h, int(np.ceil(h * resize_range)) + 1))
    new_w, new_h = min(new_w, padded_size), min(new_h, padded_size)
    resized = img.resize((new_w, new_h), Image.BILINEAR)

    left = int(rng.integers(0, padded_size - new_w + 1))
    top = int(rng.integers(0, padded_size - new_h + 1))
    canvas = Image.new(img.mode, (padded_size, padded_size), 0)
    canvas.paste(resized, (left, top))
    return canvas


_REGISTRY: dict[str, Callable[..., Image.Image]] = {
    "jpeg": jpeg_compression,
    "bitdepth": bit_depth_reduction,
    "median": median_smoothing,
    "gaussian": gaussian_smoothing,
    "randomize": randomization,
}


def chain(*steps: tuple[str, dict] | str | Defense) -> Defense:
    """Compose defenses, e.g. ``chain("randomize", ("jpeg", {"quality": 75}), "median")``."""
    fns: list[Defense] = []
    for s in steps:
        if callable(s):
            fns.append(s)
            continue
        name, kwargs = (s, {}) if isinstance(s, str) else s
        if name not in _REGISTRY:
            raise KeyError(f"unknown defense {name!r}; choose from {sorted(_REGISTRY)}")
        fns.append(lambda im, f=_REGISTRY[name], kw=dict(kwargs): f(im, **kw))

    def run(img: Image.Image) -> Image.Image:
        for f in fns:
            img = f(img)
        return img

    return run


def apply_defenses(
    img: Image.Image,
    jpeg_quality: int | None = 75,
    bit_depth: int | None = 3,
    median_window: int | None = 2,
    gaussian_sigma: float | None = None,
    randomization_resize_range: float | None = 1.1,
    randomization_padded_size: int | None = None,
) -> Image.Image:
    """Default pipeline: randomize -> JPEG -> bit-depth -> median -> gaussian (``None`` skips a step)."""
    steps: list = []
    if randomization_resize_range is not None:
        steps.append(("randomize", {"resize_range": randomization_resize_range, "padded_size": randomization_padded_size}))
    if jpeg_quality is not None:
        steps.append(("jpeg", {"quality": jpeg_quality}))
    if bit_depth is not None:
        steps.append(("bitdepth", {"bit_depth": bit_depth}))
    if median_window is not None:
        steps.append(("median", {"window_size": median_window}))
    if gaussian_sigma is not None:
        steps.append(("gaussian", {"sigma": gaussian_sigma}))
    return chain(*steps)(img)
