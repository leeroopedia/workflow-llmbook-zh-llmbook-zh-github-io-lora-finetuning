"""
Standalone adapter merging utility.

Loads a LoRA checkpoint produced by PEFT, merges the adapter weights
back into the base model (W_merged = W + B*A), and saves the resulting
full model that can be used without any PEFT runtime dependency.
"""

import logging
from pathlib import Path

from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def merge_adapter(
    checkpoint_path: str,
    output_path: str | None = None,
    tokenizer_path: str | None = None,
) -> Path:
    """Merge a LoRA adapter checkpoint into a standalone model.

    Args:
        checkpoint_path: Path to a PEFT/LoRA checkpoint directory.
        output_path: Where to save the merged model. Defaults to
            ``{checkpoint_path}-merged``.
        tokenizer_path: Path to the tokenizer. Defaults to the
            checkpoint path itself (PEFT checkpoints include base
            model reference).

    Returns:
        Path to the saved merged model directory.
    """
    checkpoint_path = Path(checkpoint_path)
    if output_path is None:
        output_path = checkpoint_path.parent / (checkpoint_path.name + "-merged")
    output_path = Path(output_path)

    logger.info("Loading PEFT model from %s", checkpoint_path)
    peft_model = AutoPeftModelForCausalLM.from_pretrained(str(checkpoint_path))

    logger.info("Merging adapter weights into base model")
    merged_model = peft_model.merge_and_unload()

    logger.info("Saving merged model to %s", output_path)
    merged_model.save_pretrained(str(output_path))

    # Save tokenizer alongside the merged model
    tok_path = tokenizer_path or str(checkpoint_path)
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    tokenizer.save_pretrained(str(output_path))

    logger.info("Merge complete: %s", output_path)
    return output_path
