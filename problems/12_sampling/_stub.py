"""12 · Decoding: temperature, top-k, top-p, generate -- see problem.md."""
import torch
import torch.nn.functional as F


def top_k_filter(logits, k):
    """(..., V) -> new tensor, everything outside the top-k of each row set to -inf."""
    raise NotImplementedError


def top_p_filter(logits, p):
    """(..., V) -> new tensor, keep the smallest high-probability set with total mass >= p."""
    raise NotImplementedError


def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """logits (B, V) -> (B,) long. temperature == 0 -> greedy argmax."""
    raise NotImplementedError


def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None):
    """idx (B, T) long; model(idx) -> logits (B, T, V). Returns (B, T + max_new_tokens)."""
    raise NotImplementedError
