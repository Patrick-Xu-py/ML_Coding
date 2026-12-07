`assign`: build the (N, K) distance matrix and take `argmin(axis=1)`.
Either broadcast, `((X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)`, or use the expansion ‖x‖² − 2x·c + ‖c‖² (‖x‖² does not affect the argmin, so you can drop it).

---

`update`: start from `new = centroids.copy()`, then for each cluster `j`: `mask = labels == j`, `if mask.any(): new[j] = X[mask].mean(axis=0)`.
Looping over K is acceptable (K is usually small). If the interviewer wants it fully vectorized, use `np.add.at(sums, labels, X)` and `np.bincount(labels, minlength=K)`.

The empty cluster is the classic trap here: `X[mask].mean()` is NaN when the mask is all False.

---

Skeleton of `kmeans`:

```
rng = np.random.default_rng(seed)
C = X[rng.choice(len(X), size=k, replace=False)].copy() if init is None else np.array(init, dtype=float)
for _ in range(n_iters):
    labels = assign(X, C)
    new_C = update(X, labels, C)
    shift = np.linalg.norm(new_C - C, axis=1).max()
    C = new_C
    if shift < tol: break
return C, assign(X, C)
```

The final `assign` guarantees the returned labels match the returned centroids (and takes care of `n_iters=0`).
