# 03 · K-Means
<!-- lib: numpy | minutes: 25 | level: 2 -->

Implement Lloyd's algorithm in NumPy. Split it into the two steps so each can be
tested (and talked about) on its own.

1. `assign(X, centroids)` → `labels` `(N,)`: index of the nearest centroid (Euclidean)
   for every point. `X` is `(N, D)`, `centroids` is `(K, D)`. Vectorized.
2. `update(X, labels, centroids)` → new centroids `(K, D)`: the mean of the points
   assigned to each cluster. **A cluster with no points keeps its old centroid.**
3. `kmeans(X, k, n_iters=100, tol=1e-6, seed=0, init=None)` → `(centroids, labels)`
   - if `init` is given (a `(k, D)` array) use it as the starting centroids (do not modify it);
     otherwise pick `k` **distinct** data points at random with `np.random.default_rng(seed)`
   - repeat assign → update until the centroids move less than `tol` (largest
     per-centroid shift) or `n_iters` is reached
   - the returned `labels` must be consistent with the returned `centroids`

## Follow-ups to be ready for
- Does it always converge? To the global optimum? What is the objective?
- Complexity per iteration. How would you make it work for 100M points? (mini-batch k-means)
- k-means++ initialization: what is it, why does it help?
- How do you pick `k`?
- Where does k-means show up in retrieval? (IVF coarse quantizer, product quantization)
