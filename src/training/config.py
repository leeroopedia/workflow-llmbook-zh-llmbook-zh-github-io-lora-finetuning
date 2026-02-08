"""
Training configuration with LoRA-specific hyperparameters.

Extends HuggingFace ``TrainingArguments`` with fields for model path,
dataset, sequence length, and LoRA adapter settings.
"""

from dataclasses import dataclass
from typing import Optional

from transformers import TrainingArguments
from transformers.hf_argparser import HfArg


@dataclass
class TrainingConfig(TrainingArguments):
    """Extended training arguments for LoRA fine-tuning.

    Inherits all standard HuggingFace training arguments and adds
    fields for model specification, dataset path, and LoRA configuration.
    """

    # Model
    model_name_or_path: str = HfArg(
        default=None,
        help="HuggingFace model ID or local path (e.g., meta-llama/Llama-2-7b-hf).",
    )

    # Dataset
    dataset: str = HfArg(
        default="",
        help="Path to the JSON training dataset file.",
    )

    # Sequence length
    model_max_length: int = HfArg(
        default=2048,
        help="Maximum sequence length for tokenization and training.",
    )

    # Checkpoint settings
    save_only_model: bool = HfArg(
        default=True,
        help="Save only model weights (skip optimizer/scheduler state).",
    )

    # Precision
    bf16: bool = HfArg(
        default=True,
        help="Use BF16 mixed precision training.",
    )

    # LoRA hyperparameters
    lora: Optional[bool] = HfArg(
        default=False,
        help="Enable LoRA fine-tuning.",
    )

    lora_r: Optional[int] = HfArg(
        default=16,
        help='LoRA rank (low-rank dimension). Typical values: 8-64.',
    )

    lora_alpha: Optional[int] = HfArg(
        default=16,
        help="LoRA scaling factor. Effective scaling = alpha / r.",
    )

    lora_dropout: Optional[float] = HfArg(
        default=0.05,
        help="Dropout probability for LoRA layers.",
    )
