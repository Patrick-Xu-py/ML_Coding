import numpy as np


def log_softmax(scores):
    m = scores.max(axis=1, keepdims=True)                                   # (B, 1)
    lse = m + np.log(np.exp(scores - m).sum(axis=1, keepdims=True))         # (B, 1)
    return scores - lse
