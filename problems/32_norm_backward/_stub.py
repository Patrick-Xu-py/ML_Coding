import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    raise NotImplementedError


def layernorm_backward(dout, cache):
    raise NotImplementedError


def rmsnorm(x, weight, eps=1e-6):
    raise NotImplementedError
