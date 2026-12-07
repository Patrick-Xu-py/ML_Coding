# 01 · Softmax and cross-entropy
<!-- lib: numpy | minutes: 15 | level: 1 -->

Implement the classification head that everything else sits on, in NumPy, and make it
**numerically stable** — the interviewer will try logits like `1000` and `-1000`.

1. `softmax(logits, axis=-1)` — works for any shape, normalizes along `axis`.
2. `log_softmax(logits, axis=-1)` — must not be computed as `np.log(softmax(x))`
   (that gives `-inf` as soon as a probability underflows to 0).
3. `cross_entropy(logits, y)` — `logits` is `(N, C)`, `y` is `(N,)` integer class ids.
   Return the **mean** negative log-likelihood as a float.
4. `cross_entropy_grad(logits, y)` — gradient of that mean loss w.r.t. `logits`, shape `(N, C)`.

## Example

```python
softmax(np.array([1.0, 2.0, 3.0]))        # [0.0900, 0.2447, 0.6652]
cross_entropy(np.zeros((4, 10)), y)        # log(10) = 2.3026 for any y
```

## Follow-ups to be ready for
- Why does subtracting the max not change the result? What overflows without it?
- Derive the gradient. Why is it `softmax - one_hot`?
- What does label smoothing change in the loss and in the gradient?
- Why do frameworks take logits (`CrossEntropyLoss`) instead of probabilities?
