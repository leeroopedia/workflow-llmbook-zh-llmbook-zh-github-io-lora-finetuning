"""
LoRA fine-tuning training loop.

Orchestrates the full training pipeline:
1. Parse arguments and load configuration
2. Initialize tokenizer and base model
3. Apply LoRA adapters via PEFT
4. Train using HuggingFace Trainer
5. Merge adapter weights back into the base model
"""

import logging
import os

from peft import (
    AutoPeftModelForCausalLM,
    LoraConfig,
    TaskType,
    get_peft_model,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
)
from transformers.integrations.deepspeed import (
    is_deepspeed_zero3_enabled,
    unset_hf_deepspeed_config,
)

from src.data.collator import DataCollatorForSupervisedDataset
from src.data.sft_dataset import SFTDataset
from src.training.config import TrainingConfig

logger = logging.getLogger(__name__)


def _apply_lora(model, args: TrainingConfig):
    """Wrap the model with LoRA adapters.

    Args:
        model: Base pretrained model.
        args: Training config with LoRA hyperparameters.

    Returns:
        PeftModel with LoRA adapters injected.
    """
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def _merge_checkpoints(args: TrainingConfig, tokenizer) -> None:
    """Merge LoRA adapter weights into base model for each checkpoint.

    Iterates over checkpoint directories in ``output_dir``, loads each
    as a PEFT model, merges adapter weights into the base model, and
    saves the resulting standalone model.

    Args:
        args: Training config with output directory.
        tokenizer: Tokenizer to save alongside merged models.
    """
    if is_deepspeed_zero3_enabled():
        logger.info("Disabling DeepSpeed ZeRO-3 for adapter merging")
        unset_hf_deepspeed_config()

    for subdir in os.listdir(args.output_dir):
        if not subdir.startswith("checkpoint"):
            continue

        checkpoint_path = os.path.join(args.output_dir, subdir)
        save_path = checkpoint_path + "-merged"
        logger.info("Merging adapter from %s -> %s", checkpoint_path, save_path)

        peft_model = AutoPeftModelForCausalLM.from_pretrained(checkpoint_path)
        merged_model = peft_model.merge_and_unload()
        merged_model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)

        logger.info("Saved merged model to %s", save_path)


def run_training(args: TrainingConfig = None) -> None:
    """Execute the full LoRA fine-tuning pipeline.

    If ``args`` is None, parses command-line arguments. Otherwise uses
    the provided configuration.

    Args:
        args: Optional pre-built training configuration.
    """
    if args is None:
        parser = HfArgumentParser(TrainingConfig)
        args = parser.parse_args_into_dataclasses()[0]

    # Load tokenizer
    logger.info("Loading tokenizer from %s", args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        model_max_length=args.model_max_length,
        padding_side="right",
        add_eos_token=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    logger.info("Loading base model from %s", args.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        attn_implementation="flash_attention_2",
    )

    # Apply LoRA adapters
    if args.lora:
        logger.info(
            "Applying LoRA (r=%d, alpha=%d, dropout=%.2f)",
            args.lora_r, args.lora_alpha, args.lora_dropout,
        )
        model = _apply_lora(model, args)

    # Load dataset
    logger.info("Loading dataset from %s", args.dataset)
    train_dataset = SFTDataset(args.dataset, tokenizer, args.model_max_length)
    data_collator = DataCollatorForSupervisedDataset(tokenizer)

    # Train
    trainer = Trainer(
        model=model,
        args=args,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    logger.info("Starting training")
    trainer.train()

    # Save final checkpoint
    final_path = os.path.join(args.output_dir, "checkpoint-final")
    trainer.save_model(final_path)
    trainer.save_state()
    logger.info("Saved final checkpoint to %s", final_path)

    # Merge LoRA adapters
    if args.lora:
        logger.info("Merging LoRA adapters into base model")
        _merge_checkpoints(args, tokenizer)

    logger.info("Training complete")
