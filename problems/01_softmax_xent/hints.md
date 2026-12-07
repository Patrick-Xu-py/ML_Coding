Stability comes from one identity: softmax(x) = softmax(x − c) for any constant c. Choose c = max(x): the largest exponent becomes exp(0) = 1, so nothing overflows, and the terms that underflow to 0 were negligible anyway.

`z = logits - logits.max(axis=axis, keepdims=True)` — you need `keepdims=True` for it to broadcast back.

---

`log_softmax(x) = x − logsumexp(x)`, where `logsumexp(x) = m + log(sum(exp(x − m)))` and m = max(x).
Never compute probabilities first and take the log afterwards.

`cross_entropy` sits directly on `log_softmax`: `-log_softmax(logits)[np.arange(N), y].mean()`.

---

Gradient: for one sample dL/dlogits = softmax(logits) − one_hot(y). The loss is a mean, so divide by N as well:

```
p = softmax(logits)
p[np.arange(N), y] -= 1
return p / N
```
