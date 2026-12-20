"""DIVER-1 attention must not apply dropout in eval mode (frozen feature caching)."""

import importlib.util
from pathlib import Path

import pytest
import torch

ENCODER_PATH = (
    Path(__file__).resolve().parents[2]
    / "models/diver/DIVER-1/models/original_moirai_encoder.py"
)


def _load_encoder_module():
    # Load by path: DIVER-1's package is also named `models`, which would clash with ours.
    spec = importlib.util.spec_from_file_location("diver1_moirai_encoder", ENCODER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("flash_attention", [True, False])
def test_attention_dropout_only_applies_in_training(flash_attention):
    encoder = _load_encoder_module()
    torch.manual_seed(0)
    attn = encoder.GroupedQueryAttention(
        dim=16,
        num_heads=4,
        num_groups=2,
        attn_dropout_p=0.5,
        flash_attention=flash_attention,
    )
    x = torch.randn(2, 6, 16)
    mask = torch.ones(2, 6, 6, dtype=torch.bool)

    attn.eval()
    with torch.no_grad():
        torch.manual_seed(1)
        first = attn(x, x, x, attn_mask=mask)
        torch.manual_seed(2)
        second = attn(x, x, x, attn_mask=mask)
    torch.testing.assert_close(first, second, rtol=0, atol=0)

    attn.train()
    with torch.no_grad():
        torch.manual_seed(1)
        first = attn(x, x, x, attn_mask=mask)
        torch.manual_seed(2)
        second = attn(x, x, x, attn_mask=mask)
    assert not torch.equal(first, second)
