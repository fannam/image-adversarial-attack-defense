from types import SimpleNamespace

import pytest
import torch

from vlm_adversarial import QwenImageLayout


@pytest.fixture
def layout():
    return QwenImageLayout(patch_size=2, merge_size=2, temporal_patch_size=2, image_mean=(0.5,) * 3, image_std=(0.5,) * 3)


@pytest.fixture
def grid_thw():
    return torch.tensor([[1, 4, 6]])  # 8x12 px image, 24 patches


@pytest.fixture
def pixel_values(layout, grid_thw):
    torch.manual_seed(0)
    img = torch.rand(1, 1, 3, 8, 12).expand(1, 2, 3, 8, 12)  # still image: duplicated frames
    return layout.patchify((img - 0.5) / 0.5, grid_thw)


class TinyVision(torch.nn.Module):
    """Stand-in for a Qwen vision tower: per-patch linear + 2x2-merge pooling."""

    def __init__(self, feature_dim, hidden=16):
        super().__init__()
        torch.manual_seed(1)
        self.proj = torch.nn.Linear(feature_dim, hidden)
        self.merge = torch.nn.Linear(hidden * 4, hidden)

    def forward(self, hidden_states, grid_thw):
        h = torch.tanh(self.proj(hidden_states))
        return SimpleNamespace(last_hidden_state=h, pooler_output=self.merge(h.reshape(-1, h.shape[-1] * 4)))


@pytest.fixture
def vision(layout):
    return TinyVision(layout.feature_dim)
