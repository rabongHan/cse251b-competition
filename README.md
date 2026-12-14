# CSE 251B Spring 2026 — NanoGPT Competition

My fork and entry for the CSE 251B NanoGPT competition. Solo entry by [rabongHan](https://github.com/rabongHan).

The goal: train a transformer language model with ≤100M parameters that achieves the lowest possible perplexity on a held-out FineWeb-Edu split, under a soft compute budget of ~$20. See [`COURSE_RULES.md`](COURSE_RULES.md) for the full course-provided rules and submission specification.

## Best result (milestone)

| Metric | Value |
|---|---|
| Self-reported val PPL on `val.bin` | **205.81** |
| Best model | `baseline_a_lr2x` — 30.4M params, 800 steps, peak LR 1.2e-3 |
| HuggingFace repo | `<USER>/cse251b-rabong` |
| Compute spent so far | ~1.1 GPU-hours on an RTX 4090 ≈ $0.76 |

## Repository structure

```
.
├── README.md              # This file
├── COURSE_RULES.md        # Original course-provided README (rules + submission spec)
├── evaluate.py            # Course-provided evaluation script
├── val.bin                # Course-provided held-out val tokens (~5.17M, GPT-2 BPE)
├── model_example.py       # Course-provided example model interface
├── training/              # My training pipeline
│   ├── README.md          # Reproduction instructions
│   ├── setup_milestone.py # One-time editor: applies my edits to build-nanogpt/train_gpt2.py
│   ├── train_milestone.py # Modified training script (env-var configurable)
│   ├── model_template.py  # GPT class + load_model() compatible with evaluate.py
│   └── results_milestone.md
└── docs/                  # Course-provided supporting docs
```

Excluded from git (see `.gitignore`):
- `submissions/` — packaged checkpoints (live on HuggingFace instead)
- `checkpoints/` — raw training checkpoints (reproducible from `training/`)
- `.ipynb_checkpoints/`, `__pycache__/`, `*.pt`, `*.npy`

## Setup

### Compute environment

Training runs on an on-demand RTX 4090 from [RunPod](https://runpod.io) (US-CA-2, $0.69/hr), attached to a 120 GB persistent network volume holding the conda environment, tokenized data, and checkpoints. The volume survives pod terminations, so I only pay GPU rates while actively training.

### Software

- Ubuntu 22.04 (RunPod PyTorch 2.4 base template)
- Python 3.11 in a Miniconda env on `/workspace`
- PyTorch 2.6.0 + CUDA 12.4
- tiktoken, datasets, huggingface_hub, hf_transfer

### Data

FineWeb-Edu `sample-10BT` (~10B GPT-2 BPE tokens), tokenized with [`build-nanogpt/fineweb.py`](https://github.com/karpathy/build-nanogpt) into 99 train shards + 1 val shard, `uint16` `.npy`.

## Reproducing the milestone runs

Full instructions in [`training/README.md`](training/README.md). Short version:

```bash
# 1. Clone build-nanogpt next to this repo
git clone https://github.com/karpathy/build-nanogpt.git

# 2. Tokenize FineWeb-Edu (run build-nanogpt/fineweb.py)

# 3. Apply my edits to train_gpt2.py
cp training/setup_milestone.py training/model_template.py build-nanogpt/
cd build-nanogpt && python setup_milestone.py

# 4. Train (configurable via env vars)
RUN_NAME=baseline_a_lr2x \
N_LAYER=6 N_HEAD=6 N_EMBD=384 \
MAX_STEPS=800 WARMUP_STEPS=30 MAX_LR=1.2e-3 \
python train_milestone.py

# 5. Package and evaluate
cd ../cse251b-competition
mkdir -p submissions/baseline_a_lr2x
cp /workspace/cse251b/checkpoints/baseline_a_lr2x/model_00799.pt submissions/baseline_a_lr2x/checkpoint.pt
cp training/model_template.py submissions/baseline_a_lr2x/model.py
python evaluate.py --model_dir submissions/baseline_a_lr2x --data val.bin
```

## Milestone results

All runs use 800 optimization steps (~104.86M tokens), effective batch 131,072 tokens, sequence length 1024, AdamW + cosine LR decay to 10% of peak, seed 1337. The runs differ only in the variables stated.

| Run               | Params | L | H | d   | Peak LR  | Val PPL    |
|-------------------|-------:|--:|--:|----:|----------|-----------:|
| Random Init (sanity) | 13.4M  | 2 | 2 | 128 | —        | 59626.14   |
| baseline_a        | 30.4M  | 6 | 6 | 384 | 6e-4     | 267.52     |
| baseline_b        | 51.5M  | 8 | 8 | 512 | 6e-4     | 221.29     |
| baseline_a_lr2x   | 30.4M  | 6 | 6 | 384 | 1.2e-3   | **205.81** |

### Key finding

At a short training horizon (800 steps, ~1% of one FineWeb-Edu epoch), **LR tuning has higher leverage than parameter scaling**. Doubling peak LR at the 30M scale improves PPL by 23.0%, while a 1.7× parameter increase at fixed LR improves PPL by only 17.3%. The LR-tuned 30M model outperforms the 51.5M model with the default LR.

This suggests `build-nanogpt`'s default LR (6e-4) — chosen for 19,073-step training — is materially under-tuned at this horizon. Priority for the final phase: a proper LR/warmup sweep at the **final** training scale before committing to a long run.

## Plans for the final report

1. **Targeted LR + warmup sweep** at the final training scale.
2. **Scale tokens 50×+** (from ~105M to ≥5B) on a 60–95M parameter model.
3. **Muon optimizer** for hidden-layer weights (AdamW for embeddings and LayerNorm), following the [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) recipe.
4. **Rotary positional embeddings (RoPE)** replacing learned `wpe`.
5. *Stretch:* multi-token prediction or distillation from a frozen GPT-2 124M teacher.

## Acknowledgments

- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and [build-nanogpt](https://github.com/karpathy/build-nanogpt), which the training code derives from.
- The [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) speedrun community for techniques planned in the final phase.
- Prof. Rose Yu and the CSE 251B Spring 2026 staff for the competition setup.
- Claude (Anthropic) was used as a general-purpose assist tool for infrastructure setup, environment debugging, and report editing; all training code, experiment design, and analysis are my own.
