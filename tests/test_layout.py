import numpy as np
import pytest
import torch
from PIL import Image


def test_patchify_roundtrip(layout, grid_thw):
    x = torch.randn(24, layout.feature_dim)
    assert torch.equal(layout.patchify(layout.unpatchify(x, grid_thw), grid_thw), x)


def test_clip_bounds_and_std(layout):
    lo, hi = layout.clip_bounds()
    assert lo.shape == (1, layout.feature_dim)
    assert torch.allclose(lo, torch.full_like(lo, -1.0)) and torch.allclose(hi, torch.ones_like(hi))
    assert torch.allclose(layout.channel_std(), torch.full_like(lo, 0.5))


def test_symmetrize_temporal(layout, grid_thw):
    s = layout.symmetrize_temporal(torch.randn(24, layout.feature_dim))
    img = layout.unpatchify(s, grid_thw)
    assert torch.allclose(img[:, 0], img[:, 1])


def test_to_image_matches_real_qwen_processor(layout):
    """Invert the real Qwen2-VL image processor (no model download needed)."""
    transformers = pytest.importorskip("transformers")
    proc = transformers.Qwen2VLImageProcessor()
    from vlm_adversarial import QwenImageLayout

    lay = QwenImageLayout.from_processor(proc)
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (56, 84, 3), dtype=np.uint8))  # multiples of 28: no resize
    out = proc(images=img, return_tensors="pt")
    rec = np.asarray(lay.to_image(out["pixel_values"], out["image_grid_thw"]), dtype=np.int16)
    assert rec.shape == (56, 84, 3)
    assert np.abs(rec - np.asarray(img, dtype=np.int16)).max() <= 1
