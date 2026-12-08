import numpy as np


def topk(scores, k):
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]      # (B, k), unordered
    vals = np.take_along_axis(scores, part, axis=1)            # (B, k)
    order = np.argsort(-vals, axis=1)                          # sort only the k survivors
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(vals, order, axis=1)
