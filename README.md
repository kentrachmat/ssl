# SSL Augmentation for Extractive QA

Code for data augmentation strategies (semantic, syntactic, lexical) for extractive question answering on SQuAD v2 and PubMedQA.

## Quick Start

```bash
pip install -r requirements.txt

cp .env.example .env

torchrun --nproc_per_node=2 src/training/finetune.py \
  --dataset squad --model qwen -N 13187 --cfg baseline
```

## Experiment Types

- **baseline** - Original data only
- **semantic** - Different question aspects
- **syntactic** - Different grammar/structure
- **lexical** - Different vocabulary
- **all** - Combined (25% each)

## Models Required

Download to `MODELS_DIR` (set in `.env`):
- Qwen2.5-7B-Instruct
- Meta-Llama-3.1-8B-Instruct
- Meta-Llama-3.1-70B-Instruct (for augmentation)

## Configuration

Edit YAML files in `configs/` to customize:
- `training.yaml` - Hyperparameters (epochs, batch size, LoRA params)
- `models.yaml` - Model paths
- `paths.yaml` - Data locations