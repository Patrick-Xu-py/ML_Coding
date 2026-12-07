Stable sigmoid: use `1 / (1 + exp(-z))` for z ≥ 0 and `exp(z) / (1 + exp(z))` for z < 0, so the argument of exp is never positive.
Vectorized:

```
out = np.empty_like(z, dtype=float)
pos = z >= 0
out[pos] = 1 / (1 + np.exp(-z[pos]))
ez = np.exp(z[~pos]); out[~pos] = ez / (1 + ez)
```

(`np.where(z >= 0, a, b)` evaluates both branches, so it still overflows.)

---

Do not write the loss as `-(y*log(p) + (1-y)*log(1-p))` — once p saturates at 0 or 1 you hit log(0).
Compute it from the logits: BCE(z, y) = max(z, 0) − z·y + log(1 + exp(−|z|)), with `np.log1p`.

The gradient is clean. With `err = sigmoid(z) - y` (shape (N,)):
`dw = X.T @ err / N + l2 * w`, `db = err.mean()`.

---

Skeleton of `fit`:

```
rng = np.random.default_rng(self.seed)
self.w, self.b = np.zeros(D), 0.0
for _ in range(self.epochs):
    perm = rng.permutation(N)
    for i in range(0, N, self.batch_size):
        idx = perm[i:i + self.batch_size]
        _, dw, db = loss_and_grad(self.w, self.b, X[idx], y[idx], self.l2)
        self.w -= self.lr * dw
        self.b -= self.lr * db
```

Common bugs: never updating b; not reshuffling each epoch; forgetting to divide dw by the batch size.
