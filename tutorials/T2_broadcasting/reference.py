import torch


def center_tokens(x):
    """Subtract the per-example, per-feature mean over time."""
    return x - x.mean(dim=1, keepdim=True)
