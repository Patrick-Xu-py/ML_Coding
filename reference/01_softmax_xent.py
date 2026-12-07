"""Reference solution: 01 · Softmax and cross-entropy."""
import numpy as np


def softmax(logits, axis=-1):
    z = logits - logits.max(axis=axis, keepdims=True)   # softmax is shift-invariant; max -> exp(0) = 1
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(logits, axis=-1):
    m = logits.max(axis=axis, keepdims=True)
    lse = m + np.log(np.exp(logits - m).sum(axis=axis, keepdims=True))   # logsumexp
    return logits - lse


def cross_entropy(logits, y):
    n = logits.shape[0]
    logp = log_softmax(logits, axis=1)
    return float(-logp[np.arange(n), y].mean())


def cross_entropy_grad(logits, y):
    n = logits.shape[0]
    g = softmax(logits, axis=1)
    g[np.arange(n), y] -= 1.0        # softmax - one_hot
    return g / n                     # mean reduction
