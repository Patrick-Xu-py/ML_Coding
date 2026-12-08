# N6 · Take the top k per row without a full sort
<!-- lib: numpy | minutes: 12 | level: 1 | skill: Sorting and top-k -->

Ranking code works with **indices**, not values: you need to know which candidates won, then fetch their scores. `np.argsort` returns the indices that would sort each row in ascending order, so negate the scores to get the best first. `np.take_along_axis` then gathers a different set of columns for every row.

```python
import numpy as np

scores = np.array([[0.1, 0.9, 0.5, 0.7], [3.0, -1.0, 2.0, 5.0]])
order = np.argsort(-scores, axis=1)
assert order[:, :2].tolist() == [[1, 3], [3, 0]]
top = np.take_along_axis(scores, order[:, :2], axis=1)
assert top.tolist() == [[0.9, 0.7], [5.0, 3.0]]
```

A full sort costs O(M log M) per row even when you keep only k items. `np.argpartition(-scores, k - 1, axis=1)[:, :k]` moves the k best into the first k slots in O(M), in **no particular order**. Sort only those k afterwards and the total is O(M + k log k).

**Predict.** `scores[order[:, :2]]` looks as if it should fetch the top-2 scores. What does it index instead, and what happens for the `scores` above? Are the first k columns returned by `argpartition` sorted?

**Try it.** Implement `topk(scores, k)` for a float matrix shaped `(B, M)` with distinct scores in each row and `1 <= k <= M`. Return `(idx, vals)`, both shaped `(B, k)`: the column indices of the k largest scores in each row, best first, and the scores themselves. Select with `np.argpartition`, then order just the k survivors.

**Follow-up.** Why is the second argument `k - 1` and not `k`? What happens to each version when `k == M`?

Practice next with `topk_indices` in [problem 00](/#00), retrieval in [problem 04](/#04) and the ranking metrics in [problem 05](/#05).
