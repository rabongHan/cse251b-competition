| Run | Params | n_layer | n_head | n_embd | max_steps | LR | Val PPL | Notes |
|---|---|---|---|---|---|---|---|---|
| baseline_a | 30,357,504 | 6 | 6 | 384 | 800 | 6e-4 | 267.52 | scale baseline (small) |
| baseline_b | 51,500,032 | 8 | 8 | 512 | 800 | 6e-4 | 221.29 | size ablation (medium) |
| baseline_a_lr2x | 30,357,504 | 6 | 6 | 384 | 800 | 1.2e-3 | 205.81 | LR ablation (small, 2x LR) — BEST |
