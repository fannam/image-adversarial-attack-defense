from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vlm_adversarial import IterativeFGSM, MomentumIterativeFGSM, VisionFeatureAttack


def _check_budget(layout, grid_thw, x0, adv, eps):
    delta_pixels = (adv - x0) * 0.5  # std = 0.5
    assert delta_pixels.abs().max() <= eps + 1e-6
    lo, hi = layout.clip_bounds()
    assert (adv >= lo - 1e-6).all() and (adv <= hi + 1e-6).all()
    img = layout.unpatchify(adv, grid_thw)
    assert torch.allclose(img[:, 0], img[:, 1]), "temporal frames must stay identical"


@pytest.mark.parametrize("norm", ["inf", 2])
def test_vision_untargeted_lowers_similarity(layout, vision, pixel_values, grid_thw, norm):
    eps, step = (16 / 255, 2 / 255) if norm == "inf" else (2.0, 0.2)  # L2 budget is over the whole image
    atk = VisionFeatureAttack(vision, layout, eps=eps, eps_step=step, steps=20, norm=norm, verbose=False)
    adv = atk.generate(pixel_values, grid_thw)
    clean, out = vision(pixel_values, grid_thw), vision(adv, grid_thw)
    assert F.cosine_similarity(out.last_hidden_state, clean.last_hidden_state).mean() < 0.999
    if norm == "inf":
        _check_budget(layout, grid_thw, pixel_values, adv, eps)
    else:
        assert ((adv - pixel_values) * 0.5).norm() <= eps + 1e-5


def test_vision_targeted_and_transfer(layout, vision, pixel_values, grid_thw):
    target = vision(torch.flip(pixel_values, [0]), grid_thw)
    before = F.cosine_similarity(vision(pixel_values, grid_thw).pooler_output, target.pooler_output).mean()
    atk = VisionFeatureAttack(
        vision, layout, eps=32 / 255, steps=30, diversity_prob=0.5, tv_weight=0.05, verbose=False
    )
    adv = atk.recover(pixel_values, grid_thw, target)
    after = F.cosine_similarity(vision(adv, grid_thw).pooler_output, target.pooler_output).mean()
    assert after > before
    assert len(atk.history) == 30 and "tv" in atk.history[0]
    _check_budget(layout, grid_thw, pixel_values, adv, 32 / 255)


def test_vision_targeted_shape_mismatch(layout, vision, pixel_values, grid_thw):
    target = vision(pixel_values[:4], grid_thw)
    with pytest.raises(ValueError, match="number of patches"):
        VisionFeatureAttack(vision, layout, steps=1, verbose=False).generate(pixel_values, grid_thw, target=target)


class TinyLM(torch.nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.w = torch.nn.Linear(feature_dim, 5)

    def forward(self, pixel_values, labels, **_):
        logits = self.w(pixel_values).mean(0, keepdim=True)
        return SimpleNamespace(loss=F.cross_entropy(logits, labels))


@pytest.mark.parametrize("cls", [IterativeFGSM, MomentumIterativeFGSM])
@pytest.mark.parametrize("targeted", [False, True])
def test_language_attacks(layout, pixel_values, grid_thw, cls, targeted):
    torch.manual_seed(0)
    model = TinyLM(layout.feature_dim)
    batch = {"pixel_values": pixel_values, "labels": torch.tensor([2])}
    ce0 = model(**batch).loss.item()
    atk = cls(model, layout, targeted=targeted, eps=8 / 255, eps_step=1 / 255, steps=10, verbose=False)
    adv = atk.generate(batch)
    ce1 = model(**{**batch, "pixel_values": adv}).loss.item()
    assert (ce1 < ce0) if targeted else (ce1 > ce0)
    assert all(p.requires_grad for p in model.parameters()), "requires_grad must be restored"
    _check_budget(layout, grid_thw, pixel_values, adv, 8 / 255)
