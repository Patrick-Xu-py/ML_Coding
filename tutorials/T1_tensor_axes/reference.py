import torch


def next_token_pairs(ids):
    """Return input IDs and next-token target IDs for each row."""
    return ids[:, :-1], ids[:, 1:]
