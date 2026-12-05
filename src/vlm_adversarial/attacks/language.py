"""End-to-end attacks on the VLM's language-modeling loss.

Use :func:`vlm_adversarial.build_attack_batch` to create the ``batch``.
"""
from __future__ import annotations

import torch

from ..layout import QwenImageLayout
from .base import IterativeAttack


class LanguageModelAttack(IterativeAttack):
    """Perturb the image so the model's answer changes.

    * ``targeted=False``: maximize cross-entropy of the batch labels (the
      model's clean answer) -> the model stops giving that answer.
    * ``targeted=True``: minimize cross-entropy of the batch labels (a chosen
      ``target_text``) -> the model gives that answer.

    ``mu=0`` gives I-FGSM; ``mu>0`` gives MI-FGSM.
    """

    def __init__(self, model, layout: QwenImageLayout, *, targeted: bool = False, **kwargs):
        super().__init__(layout, **kwargs)
        self.model = model
        self.targeted = targeted

    def objective(self, adv, x0, batch):
        out = self.model(**{**batch, "pixel_values": adv.to(batch["pixel_values"].dtype)})
        ce = out.loss
        return (ce if self.targeted else -ce), {"ce": float(ce.detach())}

    def generate(self, batch: dict) -> torch.Tensor:
        """Return adversarial ``pixel_values`` for ``batch``."""
        self.model.eval()
        req = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)
        try:
            return self._run(batch["pixel_values"], batch)
        finally:
            for p, r in zip(self.model.parameters(), req):
                p.requires_grad_(r)


class IterativeFGSM(LanguageModelAttack):
    """I-FGSM (Kurakin et al., 2017) on the language-modeling loss."""

    def __init__(self, model, layout, **kwargs):
        kwargs["mu"] = 0.0
        super().__init__(model, layout, **kwargs)


class MomentumIterativeFGSM(LanguageModelAttack):
    """MI-FGSM (Dong et al., 2018) on the language-modeling loss."""

    def __init__(self, model, layout, *, mu: float = 1.0, **kwargs):
        super().__init__(model, layout, mu=mu, **kwargs)
