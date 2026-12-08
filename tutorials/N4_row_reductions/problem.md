# N4 · Keep the reduced axis for row-wise softmax
<!-- lib: numpy | minutes: 12 | level: 1 | skill: Axis reductions -->

Suppose each row holds one example's class scores. A reduction over `axis=1` combines the columns within each row. With `keepdims=True`, the reduced axis stays present with length 1, ready to broadcast back across the columns.

```python
import numpy as np

scores = np.array([[1., 2., 3.], [9., 8., 7.]])
peak = scores.max(axis=1, keepdims=True)
assert peak.shape == (2, 1)
assert (scores - peak).tolist() == [[-2., -1., 0.], [0., -1., -2.]]
```

**Predict.** What shape does `scores.max(axis=0)` produce? Which examples contribute to each of those maxima?

**Try it.** Implement `row_softmax(scores)` for a nonempty floating-point matrix of finite logits. Return class probabilities with the same shape. First subtract the maximum of each row, exponentiate with `np.exp`, then divide by the row sum. Subtracting one constant from all logits in a row cancels in the ratio and keeps the largest exponential at 1. Two equal logits should give probabilities `[0.5, 0.5]`, even if both are 1000.

Practice next with the cross-entropy calculation in [problem 01](/#01).
