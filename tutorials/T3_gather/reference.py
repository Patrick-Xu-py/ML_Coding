import torch


def token_scores(scores, ids):
    """Select scores[b, t, ids[b, t]] at every token."""
    return scores.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
