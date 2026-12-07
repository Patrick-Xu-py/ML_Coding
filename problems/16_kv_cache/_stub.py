"""16 · KV cache for chunked decoding"""
import torch


def cached_attention(q, k_new, v_new, past=None):
    """Return outputs for this chunk and the updated (keys, values) cache."""
    raise NotImplementedError
