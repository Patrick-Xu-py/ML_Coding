"""13 · Mini GPT: decoder-only transformer from scratch -- see problem.md."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """(B, T, d_model) -> (B, T, d_model); position t attends only to positions <= t."""
        raise NotImplementedError


class Block(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """Pre-LN residual block: x + attn(ln1(x)), then x + mlp(ln2(x))."""
        raise NotImplementedError


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer=2, n_head=2, d_model=64):
        super().__init__()
        raise NotImplementedError

    def forward(self, idx, targets=None):
        """idx (B, T) long -> (logits (B, T, vocab_size), loss or None)."""
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Greedy decoding -> (B, T + max_new_tokens). Crop the context to block_size."""
        raise NotImplementedError
