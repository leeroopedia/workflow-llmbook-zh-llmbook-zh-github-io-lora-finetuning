#!/usr/bin/env python3
"""
LoRA Layer Demo

Demonstrates the custom LoRA linear layer implementation. Shows how
the low-rank adapter works at the layer level, including initialization,
forward pass, and parameter counting.

Usage:
    python scripts/demo_lora_layer.py
"""

import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.lora_linear import LoRAConfig, LoRALinear

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    in_features = 768
    out_features = 768
    batch_size = 2
    seq_len = 10

    config = LoRAConfig(lora_r=16, lora_dropout=0.05)

    logger.info("Creating LoRALinear layer (in=%d, out=%d, rank=%d)",
                in_features, out_features, config.lora_r)
    layer = LoRALinear(in_features, out_features, config)

    # Count parameters
    total_params = sum(p.numel() for p in layer.parameters())
    frozen_params = layer.weight.numel() + (layer.bias.numel() if layer.bias is not None else 0)
    lora_params = sum(p.numel() for p in layer.A.parameters()) + sum(p.numel() for p in layer.B.parameters())

    logger.info("Total parameters:  %d", total_params)
    logger.info("Frozen parameters: %d", frozen_params)
    logger.info("LoRA parameters:   %d (%.2f%% of frozen)",
                lora_params, 100.0 * lora_params / frozen_params)

    # Verify B is initialized to zero (adapter starts as no-op)
    assert layer.B.weight.data.abs().sum() == 0, "B should be zero-initialized"
    logger.info("Verified: B matrix is zero-initialized (adapter is no-op at start)")

    # Forward pass
    x = torch.randn(batch_size, seq_len, in_features)
    logger.info("Input shape: %s", list(x.shape))

    with torch.no_grad():
        # Compare with plain linear (since B=0, should be identical)
        plain_output = torch.nn.functional.linear(x, layer.weight, layer.bias)
        lora_output = layer(x)
        diff = (plain_output - lora_output).abs().max().item()
        logger.info("Output shape: %s", list(lora_output.shape))
        logger.info("Max difference from plain linear (B=0): %.2e (expected ~0)", diff)

    # Simulate training: set B to non-zero
    layer.B.weight.data.normal_(std=0.01)
    with torch.no_grad():
        lora_output_after = layer(x)
        diff_after = (plain_output - lora_output_after).abs().max().item()
        logger.info("Max difference after B update: %.4f (adapter now contributes)", diff_after)

    logger.info("Demo complete")


if __name__ == "__main__":
    main()
