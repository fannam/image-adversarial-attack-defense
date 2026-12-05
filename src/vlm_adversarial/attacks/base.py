"""Shared projected-gradient machinery for every attack in this package.

All attacks optimize Qwen ``pixel_values`` directly. ``eps`` / ``eps_step`` are
always given in **pixel space** (fraction of the 0-255 range, e.g. ``8/255``)
and converted to the processor's normalized space with the per-channel std.
"""
from __future__ import annotations

from typing import Any

import torch

from ..layout import QwenImageLayout


class IterativeAttack:
    """Momentum iterative gradient attack (I-FGSM when ``mu=0``, MI-FGSM otherwise).

    Subclasses implement :meth:`objective`, returning a scalar loss to
    **minimize** plus a dict of values to log.
    """

    def __init__(
        self,
        layout: QwenImageLayout,
        *,
        eps: float = 8 / 255,
        eps_step: float = 1 / 255,
        steps: int = 50,
        mu: float = 1.0,
        norm: str | int = "inf",
        clip: bool = True,
        symmetrize_temporal: bool = True,
        verbose: bool = True,
        log_every: int = 1,
    ):
        if norm not in ("inf", float("inf"), 2):
            raise ValueError("norm must be 'inf' or 2")
        self.layout = layout
        self.eps = eps
        self.eps_step = eps_step
        self.steps = steps
        self.mu = mu
        self.norm = "inf" if norm in ("inf", float("inf")) else 2
        self.clip = clip
        self.symmetrize_temporal = symmetrize_temporal
        self.verbose = verbose
        self.log_every = max(1, log_every)
        self.history: list[dict[str, float]] = []

    # ------------------------------------------------------------- to override
    def objective(self, adv: torch.Tensor, x0: torch.Tensor, ctx: Any) -> tuple[torch.Tensor, dict[str, float]]:
        raise NotImplementedError

    # ---------------------------------------------------------------- helpers
    def _budgets(self, x: torch.Tensor):
        std = self.layout.channel_std(device=x.device, dtype=x.dtype)
        if self.norm == "inf":
            return self.eps / std, self.eps_step / std
        s = std.mean()  # L2 budget is a single scalar
        return self.eps / s, self.eps_step / s

    def _project(self, delta: torch.Tensor, eps) -> torch.Tensor:
        if self.norm == "inf":
            return torch.maximum(torch.minimum(delta, eps), -eps)
        n = delta.norm(p=2)
        return delta * torch.clamp(eps / n.clamp(min=1e-12), max=1.0)

    def _direction(self, g: torch.Tensor) -> torch.Tensor:
        if self.norm == "inf":
            return g.sign()
        return g / g.norm(p=2).clamp(min=1e-12)

    # ------------------------------------------------------------------- loop
    def _run(self, pixel_values: torch.Tensor, ctx: Any) -> torch.Tensor:
        orig_dtype = pixel_values.dtype
        x0 = pixel_values.detach().float()
        adv = x0.clone()
        momentum = torch.zeros_like(x0)
        eps, step = self._budgets(x0)
        lo, hi = self.layout.clip_bounds(device=x0.device, dtype=x0.dtype) if self.clip else (None, None)
        self.history = []

        for i in range(self.steps):
            adv.requires_grad_(True)
            loss, logs = self.objective(adv, x0, ctx)
            grad = torch.autograd.grad(loss, adv)[0].detach()
            if self.symmetrize_temporal:
                grad = self.layout.symmetrize_temporal(grad)

            if self.mu:
                momentum = self.mu * momentum + grad / (grad.abs().mean() + 1e-12)
                g = momentum
            else:
                g = grad

            with torch.no_grad():
                adv = x0 + self._project(adv - step * self._direction(g) - x0, eps)
                if lo is not None:
                    adv = torch.minimum(torch.maximum(adv, lo), hi)
            adv = adv.detach()

            logs = {"step": i, "loss": float(loss.detach()), **logs}
            self.history.append(logs)
            if self.verbose and (i % self.log_every == 0 or i == self.steps - 1):
                print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in logs.items()))

        return adv.to(orig_dtype)
