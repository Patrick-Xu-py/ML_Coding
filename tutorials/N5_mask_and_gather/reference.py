import numpy as np


def best_valid(scores, valid):
    eligible = np.where(valid, scores, -np.inf)
    cols = eligible.argmax(axis=1)
    values = eligible[np.arange(scores.shape[0]), cols]
    return np.where(valid.any(axis=1), cols, -1), values
