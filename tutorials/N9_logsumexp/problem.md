# N9 · Stay finite with log-sum-exp
<!-- lib: numpy | minutes: 12 | level: 1 | skill: Numerical stability -->

`np.exp(1000.)` overflows to `inf`, and `np.exp(-2000.)` underflows to `0`, whose log is `-inf`. A loss built from `np.log(softmax(x))` therefore breaks on confident logits even though the true answer is an ordinary number. The fix is to never leave log space: pull the row maximum `m` out of the sum first.

log Σ exp(xᵢ) = m + log Σ exp(xᵢ − m)

After the shift the largest exponent is exactly 0, so the sum is at least 1 and its log is safe.

```python
import numpy as np

x = np.array([[1000., 1000.]])
m = x.max(axis=1, keepdims=True)
lse = m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))
assert np.allclose(lse, 1000. + np.log(2.))
```

**Predict.** What does `np.log(np.exp(x).sum(axis=1))` return for the `x` above? For the row `[0., -2000.]`, what does `np.log(softmax(row))` give in the second position, and what should it be?

**Try it.** Implement `log_softmax(scores)` for a finite float matrix shaped `(B, C)`. Return the log-probabilities, same shape: each row minus its own log-sum-exp. The row `[0., -2000.]` must come back as `[0., -2000.]`, and no call may produce an overflow or a division warning.

**Follow-up.** The same habit shows up in three other guards. Where would you use `np.maximum(norm, eps)`, `np.clip(p, eps, 1 - eps)` and `np.maximum(d2, 0.)`, and what goes wrong without each?

Practice next with cross-entropy in [problem 01](/#01), the contrastive loss in [problem 11](/#11) and the softmax in lesson N4.
