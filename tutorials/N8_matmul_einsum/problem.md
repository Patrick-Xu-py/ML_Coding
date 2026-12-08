# N8 · Batched matrix products with @ and einsum
<!-- lib: numpy | minutes: 12 | level: 1 | skill: Matrix products -->

`@` treats the **last two axes** as a matrix and broadcasts every axis before them. So `(B, T, D) @ (B, D, S)` multiplies B pairs of matrices and returns `(B, T, S)`. To score every query against every key you need the keys as `(B, D, S)`, which means swapping their last two axes.

```python
import numpy as np

Q = np.array([[[1., 0.], [0., 2.]]])              # (1, 2, 2): one batch, two queries
K = np.array([[[3., 4.], [5., 6.], [7., 8.]]])    # (1, 3, 2): one batch, three keys
scores = Q @ np.swapaxes(K, -1, -2)               # (1, 2, 2) @ (1, 2, 3)
assert scores.shape == (1, 2, 3)
assert scores.tolist() == [[[3., 5., 7.], [8., 12., 16.]]]
assert np.array_equal(scores, np.einsum("btd,bsd->bts", Q, K))
```

`np.einsum` says the same thing with letters: a letter that appears in both inputs and not in the output is multiplied and summed over. Here that letter is `d`.

**Predict.** `K.T` reverses **all** axes. What shape does it give for `(B, S, D)`, and why is that not what attention needs? What does `Q @ K` do with shapes `(1, 2, 2)` and `(1, 3, 2)`?

**Try it.** Implement `scaled_dot_scores(Q, K)` for float arrays shaped `(B, T, D)` and `(B, S, D)`. Return `(B, T, S)` with `out[b, t, s] = dot(Q[b, t], K[b, s]) / sqrt(D)`. No loops.

**Follow-up.** For flat retrieval, queries `(N, D)` and documents `(M, D)`, the same idea is `Q @ Docs.T`. Why is that far cheaper in memory than broadcasting `Q[:, None, :] * Docs[None, :, :]` and summing?

Practice next with retrieval in [problem 04](/#04) and attention in [problem 10](/#10).
