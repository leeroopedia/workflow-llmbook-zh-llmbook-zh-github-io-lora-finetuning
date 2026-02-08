# LoRA Fine-tuning Workflow

> Parameter-efficient fine-tuning of large language models using Low-Rank Adaptation (LoRA), from adapter injection through training to weight merging.

## Overview

### What is this?

This project implements a complete workflow for fine-tuning large language models without updating all of their parameters. Instead of modifying every weight in a multi-billion parameter model, it injects small trainable matrices into key layers and trains only those — reducing trainable parameters to less than 1% of the total while achieving comparable performance to full fine-tuning.

### Why use this?

Full fine-tuning of large language models (7B+ parameters) requires significant GPU memory and compute. LoRA solves this by freezing the original model and adding small "adapter" matrices that learn task-specific adjustments. After training, these adapters can be merged back into the base model for deployment with zero inference overhead. This means you can:

- Fine-tune 7B+ models on consumer GPUs (e.g., a single A100 or even smaller)
- Maintain multiple lightweight task-specific adapters that share one base model
- Deploy the final model with no architectural changes or runtime dependencies

### When to use this?

Use this workflow when you need to adapt a pretrained language model to follow instructions, answer domain-specific questions, or perform a particular task — but cannot afford (in memory or compute) to update all model parameters.

**Example use cases:**
- Fine-tuning LLaMA-2 7B on custom instruction data with a single GPU
- Training multiple domain adapters (legal, medical, code) from one base model
- Quick experimentation with different training data or hyperparameters

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU with 16GB+ VRAM (24GB+ recommended for 7B models)
- Access to a HuggingFace model (e.g., `meta-llama/Llama-2-7b-hf`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-llmbook-zh-llmbook-zh-github-io-lora-finetuning.git
cd workflow-llmbook-zh-llmbook-zh-github-io-lora-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the LoRA layer demo (no GPU or model download required)
python scripts/demo_lora_layer.py

# Train with LoRA on your data
python scripts/train.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset data/alpaca_sample.json \
    --output_dir outputs/lora-llama2 \
    --lora true \
    --lora_r 16 \
    --lora_alpha 16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4

# Merge adapters into a standalone model
python scripts/merge.py --output_dir outputs/lora-llama2
```

---

## Project Structure

```
workflow-llmbook-zh-llmbook-zh-github-io-lora-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Standard LoRA training config
│   └── lora_small.yaml           # Lightweight config for quick experiments
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── lora_linear.py        # Custom LoRA layer implementation
│   ├── data/
│   │   ├── __init__.py
│   │   ├── sft_dataset.py        # Instruction dataset with loss masking
│   │   └── collator.py           # Batch collation with padding
│   ├── training/
│   │   ├── __init__.py
│   │   ├── config.py             # Training arguments + LoRA hyperparams
│   │   └── trainer.py            # Full training pipeline
│   └── merging/
│       ├── __init__.py
│       └── merge.py              # Adapter weight merging utility
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── merge.py                  # Standalone merging entry point
│   └── demo_lora_layer.py        # Interactive LoRA layer demo
└── tests/
    ├── __init__.py
    └── test_lora_linear.py       # Unit tests for LoRA layer
```

**Why this structure?** The code is organized by responsibility — model architecture, data loading, training orchestration, and post-training merging are each in their own module. This matches standard ML project conventions and keeps each file focused on a single concern. The `scripts/` directory provides clear entry points so users don't need to understand the internal module layout to run the workflow.

---

## Configuration

Training is configured through command-line arguments (which extend HuggingFace `TrainingArguments`). YAML config files in `config/` document recommended settings.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path | — |
| `dataset` | Path to JSON instruction dataset | — |
| `model_max_length` | Maximum sequence length | `2048` |
| `lora` | Enable LoRA fine-tuning | `false` |
| `lora_r` | LoRA rank (low-rank dimension) | `16` |
| `lora_alpha` | LoRA scaling factor (effective scale = alpha/r) | `16` |
| `lora_dropout` | Dropout on LoRA input path | `0.05` |
| `bf16` | Use BF16 mixed precision | `true` |
| `num_train_epochs` | Number of training epochs | `3` |
| `per_device_train_batch_size` | Batch size per GPU | `4` |
| `output_dir` | Directory for checkpoints and merged models | — |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Your Data

Create a JSON file with instruction-response pairs in Alpaca format:

```json
[
  {
    "instruction": "Summarize the following article.",
    "input": "The quick brown fox jumps over the lazy dog...",
    "output": "A fox jumps over a dog."
  },
  {
    "instruction": "Translate to French.",
    "output": "Traduire en français."
  }
]
```

Each entry needs `instruction` and `output`. The `input` field is optional.

#### 2. Train with LoRA

```bash
python scripts/train.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset path/to/your/data.json \
    --output_dir outputs/my-experiment \
    --lora true \
    --lora_r 16 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --bf16 true \
    --logging_steps 10 \
    --save_strategy epoch
```

Training automatically applies LoRA adapters, trains, saves checkpoints, and merges adapters into standalone models.

#### 3. Merge Adapters Separately (Optional)

If you want to merge adapters from a previous training run without retraining:

```bash
# Merge all checkpoints in a directory
python scripts/merge.py --output_dir outputs/my-experiment

# Merge a specific checkpoint
python scripts/merge.py \
    --checkpoint_path outputs/my-experiment/checkpoint-final \
    --output_path outputs/my-experiment/merged-final
```

Merged models are saved as standard HuggingFace models that work without PEFT.

#### 4. Use the Merged Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("outputs/my-experiment/checkpoint-final-merged")
tokenizer = AutoTokenizer.from_pretrained("outputs/my-experiment/checkpoint-final-merged")
```

### How LoRA Works

Each target linear layer (e.g., attention projections) is augmented with two small matrices:

```
output = W*x + B(A(dropout(x)))
```

- **W**: Original frozen weight matrix (d_in x d_out)
- **A**: Down-projection (d_in x r), initialized with small random values
- **B**: Up-projection (r x d_out), initialized to zeros

Since B starts at zero, the adapter initially has no effect. During training, only A and B are updated. After training, the adapter merges cleanly: `W_merged = W + B*A`.

### Advanced Options

- **DeepSpeed ZeRO-3**: Supported during training. The merge step automatically disables ZeRO-3 to materialize weights.
- **Custom target modules**: Modify the `LoraConfig` in `src/training/trainer.py` to target specific layers.
- **Multiple adapters**: Train separate adapters by changing `output_dir` and keeping the same base model.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Running the LoRA Layer Demo

```bash
python scripts/demo_lora_layer.py
```

This demonstrates the LoRA mechanism without requiring a GPU or model download.

---

## References

- [LLMBook-zh](https://github.com/LLMBook-zh/LLMBook-zh.github.io) — Source textbook implementation
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Original paper by Hu et al.
- [PEFT Library Documentation](https://huggingface.co/docs/peft) — HuggingFace parameter-efficient fine-tuning library
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — Model and training infrastructure

---

## License

MIT
