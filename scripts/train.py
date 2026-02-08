#!/usr/bin/env python3
"""
LoRA Fine-tuning Training Script

Trains a large language model using Low-Rank Adaptation (LoRA) for
parameter-efficient fine-tuning on instruction-following data.

Usage:
    # Using command-line arguments:
    python scripts/train.py \
        --model_name_or_path meta-llama/Llama-2-7b-hf \
        --dataset data/alpaca_sample.json \
        --output_dir outputs/lora-llama2 \
        --lora true \
        --lora_r 16 \
        --lora_alpha 16 \
        --num_train_epochs 3 \
        --per_device_train_batch_size 4

    # Using a YAML config (pass as deepspeed-style args):
    python scripts/train.py \
        --model_name_or_path meta-llama/Llama-2-7b-hf \
        --dataset data/alpaca_sample.json \
        --output_dir outputs/lora-llama2 \
        --lora true

    # Show all available arguments:
    python scripts/train.py --help
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import run_training

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("Starting LoRA fine-tuning workflow")
    run_training()
    logger.info("Done")


if __name__ == "__main__":
    main()
