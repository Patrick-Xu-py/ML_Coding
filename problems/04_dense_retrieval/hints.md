Cosine similarity is the dot product after L2-normalizing both sides. Normalize the documents once in `__init__` and store them; normalize the queries in `search`.
Use `np.maximum(norm, 1e-12)` before dividing so a zero vector does not give NaN. Remember `keepdims=True`, and do not modify the inputs in place.

---

`S = Qn @ self.docs.T` gives the (Q, N) score matrix. This step is O(Q·N·D) and dominates the cost.

Top-k: `k = min(k, N)`, then the same move as `topk_indices` in problem 00 —
`np.argpartition(-S, k-1, axis=1)[:, :k]` gets the unordered top k in O(N); then sort only those k, O(k log k).

---

```
part = np.argpartition(-S, k - 1, axis=1)[:, :k]          # (Q, k), unordered
part_scores = np.take_along_axis(S, part, axis=1)
order = np.argsort(-part_scores, axis=1)
ids = np.take_along_axis(part, order, axis=1)
scores = np.take_along_axis(part_scores, order, axis=1)
```

`np.take_along_axis` is the standard way to say "index each row with its own indices". Worth memorizing.
