# N1 · Broadcast across rows and columns
<!-- lib: numpy | minutes: 10 | level: 1 | skill: Broadcasting -->

One row of a feature matrix represents one example. A sensor offset belongs to a column, while a sample weight belongs to a row. Their arrays can both be one-dimensional, so the shape you give them matters.

NumPy compares shapes from the **right**. Missing leading axes act like axes of length 1. On each aligned axis, the lengths must match or one must be 1. For a matrix shaped `(2, 3)`, a vector shaped `(3,)` aligns with its columns. To apply two different row factors, turn `(2,)` into `(2, 1)` using `[:, None]`.

```python
import numpy as np

x = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
scale = np.array([2, 3])
assert (x + bias).tolist() == [[11, 22, 33], [14, 25, 36]]
assert (x * scale[:, None]).tolist() == [[2, 4, 6], [12, 15, 18]]
```

**Predict.** What happens with `x * scale`? The trailing lengths 3 and 2 conflict. On a square matrix the operation would succeed, but the factors would scale columns. Test both shapes when debugging.

**Try it.** Implement `calibrate(x, offsets, weights)`. Given shapes `(B, F)`, `(F,)`, and `(B,)`, return a new array whose entry at `[b, f]` is `(x[b, f] - offsets[f]) * weights[b]`. Use broadcasting without loops or tiling. Preserve the input arrays.

Practice next with the drills in lesson N2, then the array operations in [problem 00](/#00) and the feature matrix in [problem 02](/#02).
