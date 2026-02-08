#!/usr/bin/env python3
"""
Standalone Adapter Merging Script

Merges LoRA adapter weights from a PEFT checkpoint back into the base
model, producing a standalone model that requires no PEFT runtime.

Usage:
    # Merge a single checkpoint:
    python scripts/merge.py \
        --checkpoint_path outputs/lora-llama2/checkpoint-final \
        --output_path outputs/lora-llama2/merged-final

    # Merge all checkpoints in an output directory:
    python scripts/merge.py \
        --output_dir outputs/lora-llama2

    # Show help:
    python scripts/merge.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.merging.merge import merge_adapter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--checkpoint_path",
        type=str,
        help="Path to a single PEFT/LoRA checkpoint directory.",
    )
    group.add_argument(
        "--output_dir",
        type=str,
        help="Directory containing checkpoint-* subdirectories to merge.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Where to save the merged model (only with --checkpoint_path).",
    )
    args = parser.parse_args()

    if args.checkpoint_path:
        result = merge_adapter(args.checkpoint_path, args.output_path)
        logger.info("Merged model saved to %s", result)
    else:
        # Merge all checkpoints in the directory
        merged_count = 0
        for subdir in sorted(os.listdir(args.output_dir)):
            if subdir.startswith("checkpoint") and not subdir.endswith("-merged"):
                checkpoint = os.path.join(args.output_dir, subdir)
                result = merge_adapter(checkpoint)
                logger.info("Merged: %s -> %s", checkpoint, result)
                merged_count += 1
        if merged_count == 0:
            logger.warning("No checkpoint directories found in %s", args.output_dir)
        else:
            logger.info("Merged %d checkpoint(s)", merged_count)


if __name__ == "__main__":
    main()
