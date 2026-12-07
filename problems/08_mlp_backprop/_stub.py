"""08 · Two-layer MLP with manual backprop -- see problem.md."""
import numpy as np


class MLP:
    def __init__(self, d_in, d_hidden, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(size=(d_in, d_hidden)) * np.sqrt(2.0 / d_in),      # He init
            "b1": np.zeros(d_hidden),
            "W2": rng.normal(size=(d_hidden, d_out)) * np.sqrt(2.0 / d_hidden),
            "b2": np.zeros(d_out),
        }

    def forward(self, X):
        """(N, d_in) -> logits (N, d_out)."""
        raise NotImplementedError

    def loss(self, X, y):
        """Mean cross-entropy of forward(X) against integer labels y -> float."""
        raise NotImplementedError

    def backward(self, X, y):
        """-> {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}, gradients of loss(X, y)."""
        raise NotImplementedError

    def step(self, grads, lr):
        """In-place SGD update of self.params."""
        raise NotImplementedError

    def fit(self, X, y, lr=0.5, epochs=200):
        """Full-batch gradient descent -> list of the loss at every epoch."""
        raise NotImplementedError
