"""Perceptual and feature-space comparisons."""
from __future__ import annotations

import numpy as np
from PIL import Image


def compare_images(a: Image.Image, b: Image.Image) -> dict[str, float]:
    """MSE, PSNR, SSIM and L_inf (0-255 scale) between two same-size RGB images."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        raise ValueError(f"image shapes differ: {x.shape} vs {y.shape}")
    return {
        "MSE": float(np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)),
        "PSNR": float(peak_signal_noise_ratio(x, y, data_range=255)),
        "SSIM": float(structural_similarity(x, y, channel_axis=-1, data_range=255)),
        "L_inf": int(np.max(np.abs(x.astype(np.int16) - y.astype(np.int16)))),
    }


def feature_similarity(a, b) -> dict[str, float]:
    """Mean cosine similarity of two vision-encoder outputs (hidden and pooled)."""
    import torch.nn.functional as F

    return {
        "hidden_cos": float(F.cosine_similarity(a.last_hidden_state, b.last_hidden_state, dim=-1).mean()),
        "pooler_cos": float(F.cosine_similarity(a.pooler_output, b.pooler_output, dim=-1).mean()),
    }
