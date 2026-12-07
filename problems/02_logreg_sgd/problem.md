# 02 · Logistic regression with mini-batch SGD
<!-- lib: numpy | minutes: 25 | level: 2 -->

The classic "write a model and its training loop from scratch" question. Binary
logistic regression, NumPy only.

1. `sigmoid(z)` — stable for `z = ±1000` (no overflow warning, no NaN).
2. `loss_and_grad(w, b, X, y, l2=0.0)` — returns `(loss, dw, db)` where

   `loss = mean( BCE(sigmoid(X @ w + b), y) ) + 0.5 * l2 * ||w||²`

   `X` is `(N, D)`, `y` is `(N,)` with values in `{0, 1}`, `w` is `(D,)`, `b` a float.
   The bias is not regularized.
3. `class LogisticRegression` with
   - `__init__(self, lr=0.1, epochs=100, batch_size=32, l2=0.0, seed=0)`
   - `fit(self, X, y)` — mini-batch SGD, reshuffle every epoch, initialize `w = 0, b = 0`;
     store the result in `self.w` (shape `(D,)`) and `self.b`. Returns `self`.
   - `predict_proba(self, X)` → `(N,)` probabilities of class 1
   - `predict(self, X)` → `(N,)` ints in `{0, 1}` (threshold 0.5)

## Follow-ups to be ready for
- Derive `dw`. Why does it have the same form as for linear regression with MSE?
- Is the loss convex? What happens to `||w||` on linearly separable data without L2?
- How would you compute the loss directly from logits so it never hits `log(0)`?
- Batch GD vs SGD vs mini-batch: trade-offs. How would you add momentum?
- Features on very different scales: what goes wrong, what do you do?
