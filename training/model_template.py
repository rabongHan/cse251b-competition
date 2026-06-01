"""Eval-compatible model.py for evaluate.py.
Defines the GPT architecture (matching train_milestone.py) and load_model().
Place this file next to checkpoint.pt in your submission dir.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass


def precompute_rope_freqs(head_dim, max_seq_len, theta=10000.0):
    """Precompute cos/sin tables for rotary positional embeddings (RoPE).
    Returns two tensors of shape (max_seq_len, head_dim/2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)            # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Apply RoPE to x of shape (B, n_head, T, head_dim).
    Pairs adjacent feature dims and rotates them by a position-dependent angle."""
    T = x.size(-2)
    cos = cos[:T]                                # (T, head_dim/2)
    sin = sin[:T]
    x1 = x[..., 0::2]                            # even features (B, H, T, hd/2)
    x2 = x[..., 1::2]                            # odd features
    rotated_even = x1 * cos - x2 * sin
    rotated_odd  = x1 * sin + x2 * cos
    out = torch.stack([rotated_even, rotated_odd], dim=-1)   # (B, H, T, hd/2, 2)
    return out.flatten(-2)                       # back to (B, H, T, head_dim)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # RoPE: precomputed cos/sin tables (no learnable params)
        head_dim = config.n_embd // config.n_head
        cos, sin = precompute_rope_freqs(head_dim, config.block_size)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # Apply RoPE to query and key (not value)
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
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
        # No wpe — positional info is injected via RoPE inside each attention layer.
        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),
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
        x = self.transformer.wte(idx)   # no pos_emb; RoPE handles positions inside attention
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
