# N3 · Compare every point with every center
<!-- lib: numpy | minutes: 12 | level: 1 | skill: Broadcasting -->

To compare N points with K centers, keep a separate axis for each collection. First try the idea on scalar coordinates.

```python
import numpy as np

points = np.array([1, 4])
centers = np.array([0, 2, 5])
diff = points[:, None] - centers[None, :]
assert diff.tolist() == [[1, -1, -4], [4, 2, -1]]
```

**Predict.** If each point has D coordinates, what belongs in `diff[i, j, :]`? Align `(N, 1, D)` with `(1, K, D)`. The shared final axis pairs matching feature coordinates.

**Try it.** Implement `pairwise_l1(points, centers)` for floating-point arrays of shape `(N, D)` and `(K, D)`. Return an `(N, K)` matrix of Manhattan distances. For each pair, sum the absolute coordinate differences. Use broadcasting, `np.abs`, and a reduction. Keep both collection axes even when there is only one point or center.

**Follow-up.** Broadcasting lets you avoid copying the two inputs, but the subtraction creates an `(N, K, D)` result. If it exceeded available memory, how could you compute the output a few points at a time?

Practice next with squared Euclidean distances in [problem 00](/#00) and nearest-center assignments in [problem 03](/#03).
