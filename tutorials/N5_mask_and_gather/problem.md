# N5 · Mask scores and select one item per row
<!-- lib: numpy | minutes: 12 | level: 1 | skill: Indexing and masking -->

A retrieval system scores several candidates for each query. Boolean indexing such as `scores[valid]` packs all valid entries into one vector and loses the row boundaries. To choose one candidate per query, keep the matrix shape while masking.

```python
import numpy as np

scores = np.array([[8., 5., 3.], [1., 7., 9.]])
valid = np.array([[False, True, True], [True, True, False]])
eligible = np.where(valid, scores, -np.inf)
cols = eligible.argmax(axis=1)
assert cols.tolist() == [1, 1]
assert scores[np.arange(2), cols].tolist() == [5., 7.]
```

**Predict.** What would happen if invalid entries were replaced by 0 and all valid scores were negative? What column would `argmax` return for a row containing only negative infinity?

**Try it.** Implement `best_valid(scores, valid)` for a finite floating-point score matrix and a same-shaped boolean mask, both `(B, K)` with K at least 1. Return two arrays shaped `(B,)`: the winning integer column and its score. For ties choose the first valid maximum. For a row with no valid candidate return column `-1` and score `-np.inf`. Avoid loops over queries.

Practice next with per-row indexing in [problem 00](/#00) and retrieval in [problem 04](/#04).
