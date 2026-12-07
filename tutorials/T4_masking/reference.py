import torch


def attention_probs(scores, allowed):
    """Return attention probabilities over the allowed keys in each row."""
    return scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
