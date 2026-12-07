"""14 · Rotary position embeddings (RoPE)"""
import torch


def apply_rope(x, positions, base=10000.0):
    """Rotate adjacent channel pairs for shared or per-example positions."""
    raise NotImplementedError
