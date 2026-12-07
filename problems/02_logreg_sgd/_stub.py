"""02 · Logistic regression with mini-batch SGD -- see problem.md."""
import numpy as np


def sigmoid(z):
    """Element-wise sigmoid, stable for |z| ~ 1000."""
    raise NotImplementedError


def loss_and_grad(w, b, X, y, l2=0.0):
    """Mean BCE + 0.5 * l2 * ||w||^2 and its gradients.

    X (N, D), y (N,) in {0, 1}, w (D,), b float  ->  (loss: float, dw: (D,), db: float)
    """
    raise NotImplementedError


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
        """Mini-batch SGD from w = 0, b = 0; reshuffle every epoch. Returns self."""
        raise NotImplementedError

    def predict_proba(self, X):
        """(N, D) -> (N,) probability of class 1."""
        raise NotImplementedError

    def predict(self, X):
        """(N, D) -> (N,) ints in {0, 1}."""
        raise NotImplementedError
