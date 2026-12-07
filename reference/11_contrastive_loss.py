"""Reference solution: 11 · Contrastive loss for a dual encoder (InfoNCE)."""
import torch
import torch.nn.functional as F


def _logits(q, cands, temperature):
    return F.normalize(q, dim=-1) @ F.normalize(cands, dim=-1).T / temperature


def info_nce(q, d, temperature=0.05):
    logits = _logits(q, d, temperature)                         # (B, B): row i = query i vs all docs
    labels = torch.arange(q.size(0), device=q.device)           # positives on the diagonal
    return F.cross_entropy(logits, labels)


def symmetric_info_nce(q, d, temperature=0.05):
    logits = _logits(q, d, temperature)
    labels = torch.arange(q.size(0), device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def info_nce_hard_negatives(q, d_pos, d_neg, temperature=0.05):
    B, H, D = d_neg.shape
    cands = torch.cat([d_pos, d_neg.reshape(B * H, D)], dim=0)  # (B + B*H, D), positives first
    logits = _logits(q, cands, temperature)                     # (B, B + B*H)
    labels = torch.arange(B, device=q.device)
    return F.cross_entropy(logits, labels)
