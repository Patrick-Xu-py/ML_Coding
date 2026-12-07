import math

import torch


def grouped_attention(q, k, v, causal=True):
    batch, heads, steps, dim = q.shape
    kv_heads = k.size(1)
    grouped = q.reshape(batch, kv_heads, heads // kv_heads, steps, dim)
    scores = grouped @ k.unsqueeze(2).transpose(-2, -1) / math.sqrt(dim)
    if causal:
        future = torch.ones(steps, steps, device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    out = scores.softmax(dim=-1) @ v.unsqueeze(2)
    return out.reshape_as(q)
