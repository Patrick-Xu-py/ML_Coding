"""Reference solution: 08 · Two-layer MLP with manual backprop."""
import numpy as np


class MLP:
    def __init__(self, d_in, d_hidden, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(size=(d_in, d_hidden)) * np.sqrt(2.0 / d_in),
            "b1": np.zeros(d_hidden),
            "W2": rng.normal(size=(d_hidden, d_out)) * np.sqrt(2.0 / d_hidden),
            "b2": np.zeros(d_out),
        }

    def _forward(self, X):
        p = self.params
        z1 = X @ p["W1"] + p["b1"]              # (N, d_hidden)
        h = np.maximum(z1, 0.0)
        logits = h @ p["W2"] + p["b2"]          # (N, d_out)
        return z1, h, logits

    def forward(self, X):
        return self._forward(X)[2]

    @staticmethod
    def _log_softmax(logits):
        m = logits.max(axis=1, keepdims=True)
        return logits - (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True)))

    def loss(self, X, y):
        logp = self._log_softmax(self.forward(X))
        return float(-logp[np.arange(len(y)), y].mean())

    def backward(self, X, y):
        n = X.shape[0]
        z1, h, logits = self._forward(X)
        dlogits = np.exp(self._log_softmax(logits))          # softmax
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n                                          # (N, d_out)
        dW2 = h.T @ dlogits                                   # (d_hidden, d_out)
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ self.params["W2"].T                    # (N, d_hidden)
        dz1 = dh * (z1 > 0)                                   # ReLU gate
        dW1 = X.T @ dz1                                       # (d_in, d_hidden)
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def step(self, grads, lr):
        for k in self.params:
            self.params[k] -= lr * grads[k]

    def fit(self, X, y, lr=0.5, epochs=200):
        losses = []
        for _ in range(epochs):
            losses.append(self.loss(X, y))
            self.step(self.backward(X, y), lr)
        return losses
