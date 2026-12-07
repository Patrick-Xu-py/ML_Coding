"""15 · Grouped-query attention (GQA)"""
import torch


def grouped_attention(q, k, v, causal=True):
    """Return one attention output per query head."""
    raise NotImplementedError
