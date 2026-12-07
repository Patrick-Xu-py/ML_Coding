import torch


def token_scores(scores, ids):
    """Select scores[b, t, ids[b, t]] at every token."""
    raise NotImplementedError
