"""Reference solution: 00 · NumPy drills."""
import numpy as np


def l2_normalize(X, eps=1e-12):
    norm = np.linalg.norm(X, axis=1, keepdims=True)          # (N, 1)
    return X / np.maximum(norm, eps)


def pairwise_sq_dists(A, B):
    # ||a - b||^2 = ||a||^2 - 2 a.b + ||b||^2 ; avoids the (N, M, D) intermediate
    a2 = (A ** 2).sum(axis=1)[:, None]                        # (N, 1)
    b2 = (B ** 2).sum(axis=1)[None, :]                        # (1, M)
    return np.maximum(a2 - 2.0 * A @ B.T + b2, 0.0)


def topk_indices(scores, k):
    # argpartition is O(M) but unordered inside the top-k; sort just those k afterwards
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]     # (N, k)
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def one_hot(labels, num_classes):
    out = np.zeros((len(labels), num_classes), dtype=np.float64)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def masked_mean(X, mask):
    m = mask[:, :, None].astype(X.dtype)                      # (B, T, 1)
    total = (X * m).sum(axis=1)                               # (B, D)
    count = np.maximum(m.sum(axis=1), 1.0)                    # (B, 1)
    return total / count


def pick_per_row(P, y):
    return P[np.arange(P.shape[0]), y]


def standardize(X, eps=1e-12):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return (X - mu) / np.where(sd > eps, sd, 1.0)


def batch_iter(X, y, batch_size, rng):
    perm = rng.permutation(len(X))
    for i in range(0, len(X), batch_size):
        idx = perm[i:i + batch_size]
        yield X[idx], y[idx]
