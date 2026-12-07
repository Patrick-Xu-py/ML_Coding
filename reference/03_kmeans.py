"""Reference solution: 03 · K-Means."""
import numpy as np


def assign(X, centroids):
    # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2 ; ||x||^2 is constant per row so drop it for argmin
    d = -2.0 * X @ centroids.T + (centroids ** 2).sum(axis=1)[None, :]    # (N, K)
    return d.argmin(axis=1)


def update(X, labels, centroids):
    k = centroids.shape[0]
    sums = np.zeros_like(centroids, dtype=np.float64)
    np.add.at(sums, labels, X)                               # scatter-add points into their cluster
    counts = np.bincount(labels, minlength=k)                # (K,)
    new = np.array(centroids, dtype=np.float64)              # copy: empty clusters keep the old centroid
    nonempty = counts > 0
    new[nonempty] = sums[nonempty] / counts[nonempty, None]
    return new


def kmeans(X, k, n_iters=100, tol=1e-6, seed=0, init=None):
    if init is None:
        rng = np.random.default_rng(seed)
        C = X[rng.choice(len(X), size=k, replace=False)].astype(np.float64)
    else:
        C = np.array(init, dtype=np.float64)
    for _ in range(n_iters):
        labels = assign(X, C)
        new_C = update(X, labels, C)
        shift = np.linalg.norm(new_C - C, axis=1).max()
        C = new_C
        if shift < tol:
            break
    return C, assign(X, C)       # final assign keeps labels consistent with the returned centroids
