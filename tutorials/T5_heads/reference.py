import torch


def head_scores(q, k, n_heads):
    """Compute raw query-key dot products for each head."""
    batch, queries, width = q.shape
    dim = width // n_heads
    qh = q.reshape(batch, queries, n_heads, dim).transpose(1, 2)
    kh = k.reshape(batch, k.size(1), n_heads, dim).transpose(1, 2)
    return qh @ kh.transpose(-2, -1)
