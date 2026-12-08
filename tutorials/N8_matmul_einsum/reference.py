import numpy as np


def scaled_dot_scores(Q, K):
    # (B, T, D) @ (B, D, S) -> (B, T, S)
    return Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
