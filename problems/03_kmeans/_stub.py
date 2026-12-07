"""03 · K-Means -- see problem.md."""
import numpy as np


def assign(X, centroids):
    """X (N, D), centroids (K, D) -> labels (N,) int: nearest centroid per point."""
    raise NotImplementedError


def update(X, labels, centroids):
    """Mean of the points in each cluster -> (K, D). Empty cluster keeps its old centroid."""
    raise NotImplementedError


def kmeans(X, k, n_iters=100, tol=1e-6, seed=0, init=None):
    """Lloyd's algorithm -> (centroids (k, D), labels (N,))."""
    raise NotImplementedError
