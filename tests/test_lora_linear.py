"""Tests for the custom LoRA linear layer."""

import torch

from src.models.lora_linear import LoRAConfig, LoRALinear


def test_lora_linear_output_shape():
    config = LoRAConfig(lora_r=8, lora_dropout=0.0)
    layer = LoRALinear(64, 32, config)
    x = torch.randn(2, 10, 64)
    out = layer(x)
    assert out.shape == (2, 10, 32)


def test_lora_zero_init_is_noop():
    """B is initialized to zero, so the adapter should not change the output."""
    config = LoRAConfig(lora_r=8, lora_dropout=0.0)
    layer = LoRALinear(64, 32, config)
    layer.eval()

    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        plain = torch.nn.functional.linear(x, layer.weight, layer.bias)
        lora_out = layer(x)
    assert torch.allclose(plain, lora_out, atol=1e-6)


def test_lora_nonzero_b_changes_output():
    """After setting B to non-zero, the adapter should contribute."""
    config = LoRAConfig(lora_r=8, lora_dropout=0.0)
    layer = LoRALinear(64, 32, config)
    layer.eval()

    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        before = layer(x).clone()
    layer.B.weight.data.normal_(std=0.1)
    with torch.no_grad():
        after = layer(x)
    assert not torch.allclose(before, after, atol=1e-6)


def test_lora_parameter_count():
    config = LoRAConfig(lora_r=8, lora_dropout=0.0)
    layer = LoRALinear(64, 32, config)
    lora_params = sum(p.numel() for p in layer.A.parameters()) + \
                  sum(p.numel() for p in layer.B.parameters())
    # A: 64*8 = 512, B: 8*32 = 256
    assert lora_params == 64 * 8 + 8 * 32
