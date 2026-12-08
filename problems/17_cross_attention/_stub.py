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

    def forward(self, query, memory, key_valid=None):
        """Return projected context and per-head attention probabilities."""
        raise NotImplementedError

    def project_memory(self, memory):
        """Project the source once. Return (keys, values) in head-major layout."""
        raise NotImplementedError

    def attend_projected(self, query, cache, key_valid=None):
        """Attend to an existing encoder cache with a fresh chunk of queries."""
        raise NotImplementedError
