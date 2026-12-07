"""11 · Contrastive loss for a dual encoder (InfoNCE) -- see problem.md."""
import torch
import torch.nn.functional as F


def info_nce(q, d, temperature=0.05):
    """q (B, D), d (B, D); q[i] <-> d[i] positive, in-batch negatives -> scalar loss."""
    raise NotImplementedError


def symmetric_info_nce(q, d, temperature=0.05):
    """Average of the q->d and d->q InfoNCE losses -> scalar loss."""
    raise NotImplementedError


def info_nce_hard_negatives(q, d_pos, d_neg, temperature=0.05):
    """q (B, D), d_pos (B, D), d_neg (B, H, D) -> scalar loss over B + B*H candidates per query."""
    raise NotImplementedError
