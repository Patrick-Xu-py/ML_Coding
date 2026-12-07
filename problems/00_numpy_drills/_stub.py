"""00 · NumPy drills -- see problem.md. No Python loops over rows (except batch_iter)."""
import numpy as np


def l2_normalize(X, eps=1e-12):
    """(N, D) -> (N, D), rows have unit L2 norm; zero rows stay zero."""
    raise NotImplementedError


def pairwise_sq_dists(A, B):
    """(N, D), (M, D) -> (N, M) squared Euclidean distances."""
    raise NotImplementedError


def topk_indices(scores, k):
    """(N, M) -> (N, k) int indices of the k largest entries per row, best first."""
    raise NotImplementedError


def one_hot(labels, num_classes):
    """(N,) ints -> (N, num_classes) float array."""
    raise NotImplementedError


def masked_mean(X, mask):
    """X (B, T, D), mask (B, T) of 0/1 -> (B, D) mean over valid positions (zeros if none)."""
    raise NotImplementedError


def pick_per_row(P, y):
    """P (N, C), y (N,) ints -> (N,) with out[i] = P[i, y[i]]."""
    raise NotImplementedError


def standardize(X, eps=1e-12):
    """(N, D) -> columns with zero mean and unit std; constant columns -> zeros."""
    raise NotImplementedError


def batch_iter(X, y, batch_size, rng):
    """Yield (X_batch, y_batch) over one shuffled epoch. rng is a np.random.Generator."""
    raise NotImplementedError
