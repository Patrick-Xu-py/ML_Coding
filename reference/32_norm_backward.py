import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    centered = x - x.mean(axis=1, keepdims=True)
    inv_std = 1 / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + eps)
    norm = centered * inv_std
    return norm * gamma + beta, (norm, inv_std, gamma)


def layernorm_backward(dout, cache):
    norm, inv_std, gamma = cache
    upstream = dout * gamma
    dx = inv_std * (upstream - upstream.mean(axis=1, keepdims=True)
                    - norm * (upstream * norm).mean(axis=1, keepdims=True))
    return dx, (dout * norm).sum(axis=0), dout.sum(axis=0)


def rmsnorm(x, weight, eps=1e-6):
    return x * weight / np.sqrt(np.mean(x**2, axis=1, keepdims=True) + eps)
