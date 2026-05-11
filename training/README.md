# Training pipeline

Scripts for training and packaging GPT models for the CSE 251B competition.

- `setup_milestone.py` — one-time editor that creates `train_milestone.py` and `model_template.py` from Karpathy's `build-nanogpt/train_gpt2.py`
- `train_milestone.py` — modified trainer (env-var configurable architecture, LR, steps)
- `model_template.py` — eval-compatible `GPT` class with `load_model()` for `evaluate.py`

**See the root [README.md](../README.md) for setup, reproduction commands, and milestone results.**
