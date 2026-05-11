"""One-time setup: creates train_milestone.py and model_template.py from train_gpt2.py."""
import re

# ============================================================
# 1. Create train_milestone.py from train_gpt2.py
# ============================================================

with open('train_gpt2.py') as f:
    src = f.read()

# (a) Absolute data path (organized under /workspace/cse251b/)
src = src.replace(
    'data_root = "edu_fineweb10B"',
    'data_root = "/workspace/cse251b/data/edu_fineweb10B"'
)

# (b) Smaller micro batch for 4090 24GB
src = src.replace(
    'B = 64 # micro batch size',
    'B = 16 # micro batch size (4090 24GB)'
)

# (c) Smaller total batch (faster milestone iteration)
src = src.replace(
    'total_batch_size = 524288 # 2**19, ~0.5M, in number of tokens',
    'total_batch_size = 131072 # 2**17, 128K tokens (smaller for milestone)'
)

# (d) Configurable model architecture (env vars w/ defaults = ~95M baseline)
src = src.replace(
    'model = GPT(GPTConfig(vocab_size=50304))',
    'n_layer = int(os.environ.get("N_LAYER", 8))\n'
    'n_head  = int(os.environ.get("N_HEAD", 12))\n'
    'n_embd  = int(os.environ.get("N_EMBD", 768))\n'
    'model = GPT(GPTConfig(vocab_size=50304, n_layer=n_layer, n_head=n_head, n_embd=n_embd))'
)

# (e) Configurable training duration
src = src.replace(
    'max_steps = 19073 # 19,073 steps is ~1 epoch, if data is 10B tokens and batch size 0.5M tokens',
    'max_steps = int(os.environ.get("MAX_STEPS", 800)) # milestone short run by default'
)

# (f) Proportional warmup
src = src.replace(
    'warmup_steps = 715',
    'warmup_steps = int(os.environ.get("WARMUP_STEPS", 30))'
)

# (g) Configurable LR
src = src.replace(
    'max_lr = 6e-4',
    'max_lr = float(os.environ.get("MAX_LR", 6e-4))'
)

# (h) Configurable run name + checkpoint dir under /workspace/cse251b/
src = src.replace(
    '# create the log directory we will write checkpoints to and log to\nlog_dir = "log"',
    '# checkpoint + log dir keyed by RUN_NAME (set per experiment)\n'
    'run_name = os.environ.get("RUN_NAME", "default_run")\n'
    'log_dir = f"/workspace/cse251b/checkpoints/{run_name}"'
)

# (i) More frequent val + checkpoint cadence
src = src.replace(
    'if step % 250 == 0 or last_step:',
    'if step % 100 == 0 or last_step:'
)
src = src.replace(
    'if step > 0 and (step % 5000 == 0 or last_step):',
    'if step > 0 and (step % 200 == 0 or last_step):'
)

# (j) Save config as plain int fields (avoids pickle path issues)
src = src.replace(
    "checkpoint = {\n"
    "                    'model': raw_model.state_dict(),\n"
    "                    'config': raw_model.config,\n"
    "                    'step': step,\n"
    "                    'val_loss': val_loss_accum.item()\n"
    "                }",
    "checkpoint = {\n"
    "                    'model': raw_model.state_dict(),\n"
    "                    'block_size': raw_model.config.block_size,\n"
    "                    'vocab_size': raw_model.config.vocab_size,\n"
    "                    'n_layer': raw_model.config.n_layer,\n"
    "                    'n_head': raw_model.config.n_head,\n"
    "                    'n_embd': raw_model.config.n_embd,\n"
    "                    'step': step,\n"
    "                    'val_loss': val_loss_accum.item()\n"
    "                }"
)

# (k) Disable HellaSwag eval block (imports stay, eval body becomes a no-op)
src = re.sub(
    r'(    # once in a while evaluate hellaswag\n)'
    r'    if \(step % 250 == 0 or last_step\) and \(not use_compile\):',
    r'\1    if False:  # HellaSwag disabled for milestone',
    src,
    count=1,
)

# (l) Comment out hellaswag import (transformers dep we don't need)
src = src.replace(
    'from hellaswag import render_example, iterate_examples',
    '# from hellaswag import render_example, iterate_examples  # disabled for milestone'
)

with open('train_milestone.py', 'w') as f:
    f.write(src)
print("Wrote train_milestone.py")

# ============================================================
# 2. Create model_template.py (eval-compatible model.py)
# ============================================================

model_py = '''"""Eval-compatible model.py for evaluate.py.
Defines the GPT architecture (matching train_milestone.py) and load_model().
Place this file next to checkpoint.pt in your submission dir.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu   = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp  = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 8
    n_head: int = 12
    n_embd: int = 768


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),
            wpe  = nn.Embedding(config.block_size, config.n_embd),
            h    = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # weight tying
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx):
        """input_ids -> logits sliced to 50257 (the eval expects exactly 50257)."""
        B, T = idx.size()
        assert T <= self.config.block_size, f"sequence too long: {T} > {self.config.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        return logits[..., :50257]  # competition requires exactly 50257


def load_model(checkpoint_path: str, device: str = "cuda") -> torch.nn.Module:
    """Required interface for evaluate.py."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = GPTConfig(
        block_size=ckpt["block_size"],
        vocab_size=ckpt["vocab_size"],
        n_layer=ckpt["n_layer"],
        n_head=ckpt["n_head"],
        n_embd=ckpt["n_embd"],
    )
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model
'''

with open('model_template.py', 'w') as f:
    f.write(model_py)
print("Wrote model_template.py")
print("Setup complete.")
