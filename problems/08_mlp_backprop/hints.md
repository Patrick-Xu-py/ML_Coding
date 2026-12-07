Keep the intermediates from the forward pass (or recompute them in backward): `z1 = X @ W1 + b1`, `h = np.maximum(z1, 0)`, `logits = h @ W2 + b2`.

For the loss use the stable log-softmax from problem 01: subtract the max, `logsumexp`, then index with `[np.arange(N), y]`.

---

Backprop is the chain rule applied layer by layer from the end. Write the shape at every step:

```
dlogits = (softmax(logits) - one_hot(y)) / N      # (N, d_out)
dW2 = h.T @ dlogits                               # (d_hidden, d_out)
db2 = dlogits.sum(axis=0)                         # (d_out,)
dh  = dlogits @ W2.T                              # (N, d_hidden)
dz1 = dh * (z1 > 0)                               # ReLU's derivative is a 0/1 mask
dW1 = X.T @ dz1                                   # (d_in, d_hidden)
db1 = dz1.sum(axis=0)                             # (d_hidden,)
```

The rule to remember: for `Y = X @ W`, `dW = X.T @ dY` and `dX = dY @ W.T`; a bias gradient is the sum over the batch dimension.

---

Bug table (the gradient check tells you which parameter is wrong):
- only W1/b1 wrong: the ReLU mask is wrong (it should be `z1 > 0`) or missing.
- everything off by a constant factor: `/ N` missing, or applied twice.
- bias gradient has the wrong shape: missing `sum(axis=0)`.
- `step` must update in place: `self.params[k] -= lr * grads[k]`.
