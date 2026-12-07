"""01 · Softmax and cross-entropy -- see problem.md."""
import numpy as np


def softmax(logits, axis=-1):
    """Any shape -> same shape, sums to 1 along `axis`. Must survive logits like 1000."""
    raise NotImplementedError


def log_softmax(logits, axis=-1):
    """Any shape -> same shape. Do not compute it as log(softmax(x))."""
    raise NotImplementedError


def cross_entropy(logits, y):
    """logits (N, C), y (N,) int class ids -> float, mean negative log-likelihood."""
    raise NotImplementedError


def cross_entropy_grad(logits, y):
    """Gradient of cross_entropy(logits, y) w.r.t. logits -> (N, C)."""
    raise NotImplementedError
