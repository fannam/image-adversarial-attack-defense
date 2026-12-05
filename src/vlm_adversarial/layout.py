"""Geometry of Qwen2/2.5/3/3.5-VL ``pixel_values``.

The Qwen image processor resizes, normalizes and *patchifies* an image into a
2-D tensor of shape ``(num_patches, C * T * P * P)`` where

* ``C`` = 3 colour channels,
* ``T`` = ``temporal_patch_size`` (a still image is repeated ``T`` times),
* ``P`` = ``patch_size``.

Every attack in this library optimizes directly in that space, so we need to
know which feature belongs to which channel (for clip bounds / eps scaling),
how to keep the ``T`` duplicated frames consistent, and how to go back and
forth between ``pixel_values`` and a regular image. :class:`QwenImageLayout`
bundles all of that.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from PIL import Image

# forward patchify permutation used by the Qwen image processor, and its inverse
_FWD_PERM = (0, 3, 6, 4, 7, 2, 1, 5, 8)
_INV_PERM = (0, 6, 5, 1, 3, 7, 2, 4, 8)


@dataclass(frozen=True)
class QwenImageLayout:
    patch_size: int
    merge_size: int
    temporal_patch_size: int
    image_mean: tuple[float, ...]
    image_std: tuple[float, ...]
    channel: int = 3

    @classmethod
    def from_processor(cls, processor) -> "QwenImageLayout":
        """Build from an ``AutoProcessor`` or directly from its ``image_processor``."""
        ip = getattr(processor, "image_processor", processor)
        return cls(
            patch_size=int(ip.patch_size),
            merge_size=int(ip.merge_size),
            temporal_patch_size=int(getattr(ip, "temporal_patch_size", 2)),
            image_mean=tuple(float(v) for v in ip.image_mean),
            image_std=tuple(float(v) for v in ip.image_std),
        )

    # ------------------------------------------------------------------ dims
    @property
    def feature_dim(self) -> int:
        return self.channel * self.temporal_patch_size * self.patch_size**2

    def _check_feature_dim(self, pixel_values: torch.Tensor) -> None:
        if pixel_values.shape[-1] != self.feature_dim:
            raise ValueError(
                f"pixel_values last dim is {pixel_values.shape[-1]}, expected "
                f"C*T*P*P = {self.feature_dim} for this layout"
            )

    def _per_feature(self, values: Sequence[float], device, dtype) -> torch.Tensor:
        """Expand a per-channel vector to shape ``(1, feature_dim)``."""
        v = torch.tensor(values, device=device, dtype=dtype)
        chunk = self.feature_dim // self.channel
        idx = torch.arange(self.feature_dim, device=device) // chunk
        return v[idx].unsqueeze(0)

    # ---------------------------------------------------- normalized-space info
    def clip_bounds(self, device=None, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        """Valid range ``[(0-mean)/std, (1-mean)/std]`` per feature, each ``(1, feature_dim)``."""
        mean = self._per_feature(self.image_mean, device, dtype)
        std = self._per_feature(self.image_std, device, dtype)
        return (0.0 - mean) / std, (1.0 - mean) / std

    def channel_std(self, device=None, dtype=torch.float32) -> torch.Tensor:
        """Per-feature std ``(1, feature_dim)``: ``delta_normalized = delta_pixel / std``."""
        return self._per_feature(self.image_std, device, dtype)

    def symmetrize_temporal(self, x: torch.Tensor) -> torch.Tensor:
        """Average over the ``T`` duplicated frames so they stay identical.

        When an adversarial image is saved only frame 0 survives; the processor
        re-duplicates it on reload. Perturbation budget spent on frames 1..T-1
        would therefore be lost.
        """
        n, d = x.shape
        spatial = d // (self.channel * self.temporal_patch_size)
        x = x.view(n, self.channel, self.temporal_patch_size, spatial)
        x = x.mean(dim=2, keepdim=True).expand(-1, -1, self.temporal_patch_size, -1)
        return x.reshape(n, d)

    # ------------------------------------------------- (un)patchify, autograd-safe
    def unpatchify(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """``(num_patches, feature_dim)`` -> ``(grid_t, T, C, H, W)`` (still normalized).

        Pure view/permute/reshape, so gradients flow through it.
        """
        self._check_feature_dim(pixel_values)
        gt, gh, gw = (int(v) for v in grid_thw[0].tolist())
        m, p = self.merge_size, self.patch_size
        x = pixel_values.reshape(gt, gh // m, gw // m, m, m, self.channel, self.temporal_patch_size, p, p)
        x = x.permute(*_INV_PERM)
        return x.reshape(gt, self.temporal_patch_size, self.channel, gh * p, gw * p)

    def patchify(self, image: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`unpatchify`."""
        gt, gh, gw = (int(v) for v in grid_thw[0].tolist())
        m, p = self.merge_size, self.patch_size
        x = image.reshape(gt, self.temporal_patch_size, self.channel, gh // m, m, p, gw // m, m, p)
        x = x.permute(*_FWD_PERM).contiguous()
        return x.reshape(gt * gh * gw, self.feature_dim)

    # ------------------------------------------------------ pixel_values <-> PIL
    def to_image(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> Image.Image:
        """Undo patchify + normalize and return an RGB ``PIL.Image`` (single still image)."""
        img = self.unpatchify(pixel_values.detach().cpu().float(), grid_thw.cpu())[0, 0]  # (C, H, W)
        mean = torch.tensor(self.image_mean).view(3, 1, 1)
        std = torch.tensor(self.image_std).view(3, 1, 1)
        img = (img * std + mean).clamp(0, 1) * 255.0
        return Image.fromarray(img.permute(1, 2, 0).round().byte().numpy())

    def save_image(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, path) -> Image.Image:
        img = self.to_image(pixel_values, grid_thw)
        img.save(path)
        return img


def perturbation_map(clean: Image.Image, adv: Image.Image, amplify: float = 1.0) -> Image.Image:
    """``|adv - clean|`` as an image, optionally amplified for visibility."""
    diff = np.abs(np.asarray(adv, dtype=np.int16) - np.asarray(clean, dtype=np.int16))
    return Image.fromarray(np.clip(diff * amplify, 0, 255).astype(np.uint8))
