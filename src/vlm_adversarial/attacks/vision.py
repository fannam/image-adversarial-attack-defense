"""Prompt-agnostic attacks on the vision encoder's features.

One class covers the three notebook variants:

* **untargeted** (``target=None``): push features *away* from the clean image.
* **targeted** (``target=<features of another image>``): pull features
  *towards* the target. "Recovery" of an adversarial image towards a
  meaningful reference is the same operation: see :meth:`VisionFeatureAttack.recover`.
* **transferable**: ``diversity_prob > 0`` adds DI-FGSM input diversity and
  ``tv_weight > 0`` adds a total-variation penalty on the perturbation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..layout import QwenImageLayout
from .base import IterativeAttack


@dataclass
class _Features:
    hidden: torch.Tensor
    pooler: torch.Tensor

    @classmethod
    def of(cls, out: Any) -> "_Features":
        if isinstance(out, _Features):
            return out
        if isinstance(out, tuple):
            hidden, pooler = out
        else:
            hidden, pooler = out.last_hidden_state, out.pooler_output
        return cls(hidden.detach().float(), pooler.detach().float())


@dataclass
class _Ctx:
    grid_thw: torch.Tensor
    reference: _Features
    targeted: bool
    dtype: torch.dtype


class VisionFeatureAttack(IterativeAttack):
    def __init__(
        self,
        vision,
        layout: QwenImageLayout,
        *,
        loss: str = "cosine",
        hidden_weight: float = 0.7,
        pooler_weight: float = 0.3,
        diversity_prob: float = 0.0,
        resize_range: tuple[float, float] = (0.85, 1.0),
        tv_weight: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            vision: the vision encoder (``vlm_adversarial.vision_tower(model)``).
            layout: :class:`QwenImageLayout` of the processor.
            loss: ``"cosine"`` or ``"mse"`` feature similarity.
            hidden_weight / pooler_weight: weights of the patch features
                (``last_hidden_state``, before the merger) and the merged
                features fed to the LLM (``pooler_output``).
            diversity_prob: probability of random resize+pad each step (DI-FGSM).
            resize_range: scale range for input diversity.
            tv_weight: total-variation penalty on the perturbation.
            **kwargs: see :class:`IterativeAttack` (``eps``, ``eps_step``,
                ``steps``, ``mu``, ``norm``, ...).
        """
        super().__init__(layout, **kwargs)
        if loss not in ("cosine", "mse"):
            raise ValueError("loss must be 'cosine' or 'mse'")
        self.vision = vision
        self.loss = loss
        self.hidden_weight = hidden_weight
        self.pooler_weight = pooler_weight
        self.diversity_prob = diversity_prob
        self.resize_range = resize_range
        self.tv_weight = tv_weight

    # ------------------------------------------------------------- pieces
    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Higher = more similar."""
        if self.loss == "cosine":
            return F.cosine_similarity(a, b, dim=-1).mean()
        return -F.mse_loss(a, b)

    def _input_diversity(self, adv: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        if self.diversity_prob <= 0 or torch.rand(1).item() > self.diversity_prob:
            return adv
        img = self.layout.unpatchify(adv, grid_thw)
        gt, t, c, h, w = img.shape
        scale = float(torch.empty(1).uniform_(*self.resize_range))
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        small = F.interpolate(img.reshape(gt * t, c, h, w), size=(nh, nw), mode="bilinear", align_corners=False)
        ph, pw = h - nh, w - nw
        top = int(torch.randint(0, ph + 1, (1,))) if ph > 0 else 0
        left = int(torch.randint(0, pw + 1, (1,))) if pw > 0 else 0
        padded = F.pad(small, (left, pw - left, top, ph - top), mode="replicate")
        return self.layout.patchify(padded.reshape(gt, t, c, h, w), grid_thw)

    def _total_variation(self, delta: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        img = self.layout.unpatchify(delta, grid_thw)
        img = img.reshape(-1, *img.shape[-3:])
        return (img[..., 1:, :] - img[..., :-1, :]).abs().mean() + (img[..., 1:] - img[..., :-1]).abs().mean()

    def objective(self, adv, x0, ctx: _Ctx):
        out = self.vision(hidden_states=self._input_diversity(adv, ctx.grid_thw).to(ctx.dtype), grid_thw=ctx.grid_thw)
        cur = _Features(out.last_hidden_state.float(), out.pooler_output.float())
        logs = {}
        sim = 0.0
        if self.hidden_weight:
            s = self.similarity(cur.hidden, ctx.reference.hidden)
            sim = sim + self.hidden_weight * s
            logs["hidden_sim"] = float(s.detach())
        if self.pooler_weight:
            s = self.similarity(cur.pooler, ctx.reference.pooler)
            sim = sim + self.pooler_weight * s
            logs["pooler_sim"] = float(s.detach())
        loss = -sim if ctx.targeted else sim
        if self.tv_weight:
            tv = self._total_variation(adv - x0, ctx.grid_thw)
            loss = loss + self.tv_weight * tv
            logs["tv"] = float(tv.detach())
        return loss, logs

    # ---------------------------------------------------------------- API
    def generate(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, *, clean=None, target=None) -> torch.Tensor:
        """Return adversarial ``pixel_values``.

        Args:
            pixel_values, grid_thw: the image to perturb (see :func:`encode_image`).
            clean: optional precomputed vision output of the clean image
                (used as the reference for an untargeted attack).
            target: vision output (or ``(hidden, pooler)`` tuple) of a target
                image. If given, the attack is targeted.
        """
        self.vision.eval()
        for p in self.vision.parameters():
            p.requires_grad_(False)

        if target is not None:
            reference, targeted = _Features.of(target), True
        else:
            if clean is None:
                with torch.no_grad():
                    clean = self.vision(hidden_states=pixel_values, grid_thw=grid_thw)
            reference, targeted = _Features.of(clean), False

        if targeted and self.hidden_weight and reference.hidden.shape[0] != pixel_values.shape[0]:
            raise ValueError(
                "target image has a different number of patches; resize both images to the same "
                "size or set hidden_weight=0 to match only pooled features"
            )

        ctx = _Ctx(grid_thw, reference, targeted, pixel_values.dtype)
        return self._run(pixel_values, ctx)

    def recover(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, reference) -> torch.Tensor:
        """Pull an (adversarial) image's features towards a ``reference`` image's features."""
        return self.generate(pixel_values, grid_thw, target=reference)
