"""Reference solution: 10 · Scaled dot-product and multi-head self-attention."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))       # (..., Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))          # True = may attend
    attn = scores.softmax(dim=-1)
    return attn @ v, attn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split(self, t):
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)     # (B, H, T, d_head)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = self._split(self.q_proj(x)), self._split(self.k_proj(x)), self._split(self.v_proj(x))
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)                                       # (B, 1, T, T): broadcast over heads
        out, _ = scaled_dot_product_attention(q, k, v, mask)               # (B, H, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, D)               # merge heads
        return self.out_proj(out)
