# 00 · NumPy drills
<!-- lib: numpy | minutes: 20 | level: 1 -->

Eight tiny functions. None of them is an interview question on its own, but every
ML-coding question is assembled from these moves: broadcasting, `axis` / `keepdims`,
fancy indexing, `argsort` / `argpartition`, masking. The goal is to get them back
into your fingers so that in the interview you spend your time on the algorithm,
not on "which axis was it again".

**Rule: no Python `for` loops over rows** (except in `batch_iter`).

| # | function | what it does |
|---|---|---|
| 1 | `l2_normalize(X)` | `(N, D)` → each row scaled to unit L2 norm. An all-zero row stays all-zero (no NaN). |
| 2 | `pairwise_sq_dists(A, B)` | `(N, D)`, `(M, D)` → `(N, M)` squared Euclidean distances. |
| 3 | `topk_indices(scores, k)` | `(N, M)` → `(N, k)` column indices of the `k` largest scores in each row, **best first**. |
| 4 | `one_hot(labels, num_classes)` | `(N,)` ints → `(N, C)` float array. |
| 5 | `masked_mean(X, mask)` | `X` `(B, T, D)`, `mask` `(B, T)` of 0/1 → `(B, D)` mean over the positions where `mask == 1`. A row with no valid position returns zeros. |
| 6 | `pick_per_row(P, y)` | `P` `(N, C)`, `y` `(N,)` ints → `(N,)` with `out[i] = P[i, y[i]]`. |
| 7 | `standardize(X)` | `(N, D)` → every column to zero mean, unit std. A constant column becomes all zeros. |
| 8 | `batch_iter(X, y, batch_size, rng)` | generator of `(X_batch, y_batch)`: one shuffled pass over the data, every sample exactly once, last batch may be smaller. Shuffle with `rng.permutation`. |

If you blank on an API, look at `CHEATSHEET.md` first — that is what it is for.
