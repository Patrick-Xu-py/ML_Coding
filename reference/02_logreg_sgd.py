"""Reference solution: 02 · Logistic regression with mini-batch SGD."""
import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))      # exp of a non-positive number: no overflow
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def loss_and_grad(w, b, X, y, l2=0.0):
    n = X.shape[0]
    z = X @ w + b                                              # (N,)
    # BCE from logits: max(z, 0) - z*y + log(1 + exp(-|z|))  -- never takes log(0)
    bce = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    loss = bce.mean() + 0.5 * l2 * float(w @ w)
    err = sigmoid(z) - y                                       # dL/dz per sample
    dw = X.T @ err / n + l2 * w
    db = err.mean()
    return float(loss), dw, float(db)


class LogisticRegression:
    def __init__(self, lr=0.1, epochs=100, batch_size=32, l2=0.0, seed=0):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.seed = seed
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                _, dw, db = loss_and_grad(self.w, self.b, X[idx], y[idx], self.l2)
                self.w -= self.lr * dw
                self.b -= self.lr * db
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
