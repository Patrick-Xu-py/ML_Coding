"""17 · Multi-head cross-attention with reusable encoder memory."""
import math

import torch
from torch import nn


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, memory_dim, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(memory_dim, d_model)
        self.v_proj = nn.Linear(memory_dim, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, query, memory, key_valid=None):
        return self.attend_projected(query, self.project_memory(memory), key_valid)

    def project_memory(self, memory):
        return self._split_heads(self.k_proj(memory)), self._split_heads(self.v_proj(memory))

    def attend_projected(self, query, cache, key_valid=None):
        keys, values = cache
        q = self._split_heads(self.q_proj(query))
        scores = (q @ keys.transpose(-1, -2)) / math.sqrt(self.d_head)
        if key_valid is not None:
            allowed = key_valid[:, None, None, :]
            has_source = key_valid.any(dim=-1)
            scores = scores.masked_fill(~allowed, float("-inf"))
            scores = scores.masked_fill(~has_source[:, None, None, None], 0)
        weights = scores.softmax(dim=-1)
        if key_valid is not None:
            weights = weights.masked_fill(~allowed, 0)
        context = (weights @ values).transpose(1, 2).reshape_as(query)
        output = self.out_proj(context)
        if key_valid is not None:
            output = output.masked_fill(~has_source[:, None, None], 0)
        return output, weights


# Interview answer notes
# 1. The variance is d. Dividing by sqrt(d) keeps the scale near one.
#    Large unscaled logits tend to concentrate softmax on a few keys.
# 2. Head count only changes the split. Q and output contribute 2*D*D
#    weights, K and V contribute 2*M*D, and the biases contribute 4*D.
# 3. Source tokens are already known. Decoder self-attention needs causality.
#    All -inf logits make ordinary softmax undefined. Guard rows before softmax.
# 4. Each matrix product costs O(B*H*T*S*d). Returning all weights takes B*H*T*S scalars.
# 5. Reuse source K/V projections. Each new query still scores S keys and mixes S
#    values. The encoder cache has fixed length S. Decoder self-attention appends
#    new K/V as the generated prefix grows.
# 6. Right alignment puts B on the query axis T. With B=T=2, give the examples
#    opposite single-key masks and check that both queries of each example choose
#    the same key. Repeat with B=2, T=3 to catch the dimension mismatch.
