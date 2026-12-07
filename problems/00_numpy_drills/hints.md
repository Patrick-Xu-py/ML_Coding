The general recipe: work out the shape of every array first, then decide which axis to reduce over and whether you need `keepdims=True` so the result broadcasts back.

- `l2_normalize`: `np.linalg.norm(X, axis=1, keepdims=True)`; take `np.maximum` with `eps` before dividing.
- `standardize`: `mean(axis=0)` / `std(axis=0)`; a constant column has std 0, so use `np.where(std > eps, std, 1.0)`.
- `one_hot`: `np.eye(C)[labels]`, or build zeros and set `out[np.arange(N), labels] = 1`.
- `pick_per_row`: `P[np.arange(N), y]` (indexing with two integer arrays picks element pairs).

---

- `pairwise_sq_dists`: expand ‖a−b‖² = ‖a‖² − 2a·b + ‖b‖².
  `(A**2).sum(1)[:, None] - 2 * A @ B.T + (B**2).sum(1)[None, :]`, then `np.maximum(..., 0)` to remove the tiny negatives floating point leaves behind.
  Broadcasting `A[:, None, :] - B[None, :, :]` is also correct but allocates an (N, M, D) intermediate.
- `masked_mean`: `mask[:, :, None]` broadcasts as (B, T, 1); numerator `(X * m).sum(axis=1)`, denominator `m.sum(axis=1)`, guarded with `np.maximum(count, 1)`.

---

- `topk_indices`: the simplest version is `np.argsort(-scores, axis=1)[:, :k]`, O(M log M).
  The faster one an interviewer will ask for: `np.argpartition(-scores, k-1, axis=1)[:, :k]` is O(M) but **unordered within the top k**, so sort those k afterwards:
  `part = np.argpartition(-scores, k-1, axis=1)[:, :k]`
  `order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)`
  `return np.take_along_axis(part, order, axis=1)`
  The `kth` argument must stay in range when `k == M` (`k-1` is safe).
- `batch_iter`: `perm = rng.permutation(len(X))`, then `for i in range(0, N, batch_size): idx = perm[i:i+batch_size]; yield X[idx], y[idx]`.
