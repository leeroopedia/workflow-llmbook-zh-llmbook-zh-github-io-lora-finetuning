"""
Custom LoRA (Low-Rank Adaptation) linear layer implementation.

Demonstrates the core LoRA mechanism: injecting trainable low-rank matrices
A and B into a frozen linear layer. The forward pass computes:

    output = W*x + B(A(dropout(x)))

where W is the frozen pretrained weight, A projects the input down to
rank r, and B projects back up to the original output dimension.

Reference:
    Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models"
    https://arxiv.org/abs/2106.09685
"""

from dataclasses import dataclass

import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoRAConfig:
    """Configuration for LoRA layer parameters.

    Args:
        lora_r: Low-rank dimension (typical values: 8-64).
        lora_dropout: Dropout probability applied before the down-projection.
    """

    lora_r: int = 16
    lora_dropout: float = 0.05


class LoRALinear(nn.Linear):
    """Linear layer augmented with a low-rank adapter.

    Extends ``nn.Linear`` by adding two small matrices A and B that form a
    low-rank update to the frozen weight matrix. Matrix A is initialized
    with a normal distribution (std=0.02) and B is initialized to zeros,
    so the adapter initially contributes nothing to the output.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        config: Object with ``lora_r`` and ``lora_dropout`` attributes.
        bias: If ``True``, adds a learnable bias to the output.

    Example::

        >>> config = LoRAConfig(lora_r=16, lora_dropout=0.05)
        >>> layer = LoRALinear(768, 768, config)
        >>> x = torch.randn(2, 10, 768)
        >>> output = layer(x)  # shape: (2, 10, 768)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        config: LoRAConfig,
        bias: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.r = config.lora_r

        # Down-projection: input space -> low-rank space
        self.A = nn.Linear(in_features, self.r, bias=False)
        # Up-projection: low-rank space -> output space
        self.B = nn.Linear(self.r, out_features, bias=False)

        # Dropout applied to input before down-projection
        self.dropout = nn.Dropout(p=config.lora_dropout)

        # Initialize A with small random values, B with zeros
        # This ensures the adapter starts as a no-op
        self.A.weight.data.normal_(std=0.02)
        self.B.weight.data.zero_()

    def forward(self, input):
        """Compute the combined frozen-weight + LoRA output.

        Args:
            input: Input tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., out_features)``.
        """
        # Original frozen linear transformation
        linear_output = F.linear(input, self.weight, self.bias)

        # LoRA low-rank update path
        lora_output = self.B(self.A(self.dropout(input)))

        return linear_output + lora_output
