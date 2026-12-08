import numpy as np

# ---------------------------------------------------------------------------
# Part 1 -- Predict. Replace each ... with the result shape as a tuple,
# or with "error" if NumPy raises. Do not run NumPy to find out.
# ---------------------------------------------------------------------------
PREDICT = {
    "p01": ...,  # (3, 4)       + (4,)
    "p02": ...,  # (3, 4)       + (3,)
    "p03": ...,  # (3, 4)       + (3, 1)
    "p04": ...,  # (3, 1)       + (1, 4)
    "p05": ...,  # (5,)         + (5, 1)
    "p06": ...,  # (2, 3, 4)    + (3, 4)
    "p07": ...,  # (2, 3, 4)    + (2, 3)
    "p08": ...,  # (2, 3, 4)    + (2, 3, 1)
    "p09": ...,  # (6, 1, 5)    + (1, 7, 5)
    "p10": ...,  # (4, 4)       + (4,)
    "p11": ...,  # (3,)         + ()          a scalar
    "p12": ...,  # (8, 1, 6, 1) + (7, 1, 5)
}


# ---------------------------------------------------------------------------
# Part 2 -- Implement. No loops, no np.tile / np.repeat / np.broadcast_to.
# ---------------------------------------------------------------------------
def center_rows(X):
    """(N, D) -> (N, D): every row minus its own mean."""
    raise NotImplementedError


def outer_sum(a, b):
    """(N,), (M,) -> (N, M) with out[i, j] = a[i] + b[j]."""
    raise NotImplementedError


def add_time_bias(tokens, time_bias):
    """(B, T, D), (T,) -> (B, T, D) with out[b, t, d] = tokens[b, t, d] + time_bias[t]."""
    raise NotImplementedError


def length_mask(lengths, T):
    """(B,) ints -> (B, T) bool with out[b, t] = t < lengths[b]."""
    raise NotImplementedError


def pair_mask(valid):
    """(B, T) bool -> (B, T, T) bool with out[b, i, j] = valid[b, i] and valid[b, j]."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Part 3 -- Defend. Same rules as Part 1: a shape tuple or "error", unless the
# comment asks for a nested list or an int. Do not run NumPy to find out.
# ---------------------------------------------------------------------------
FOLLOWUP = {
    # center_rows. X has shape (5, 3).
    "f01": ...,  # shape of X.mean(axis=1)
    "f02": ...,  # shape of X.mean(axis=1, keepdims=True)
    "f03": ...,  # shape of X - X.mean(axis=1)
    # Now X = np.array([[1., 3.], [10., 20.]]). It is square, so the next line runs.
    "f04": ...,  # (X - X.mean(axis=1)).tolist()            nested list, 2 x 2

    # outer_sum. a has shape (3,), b has shape (4,).
    "f05": ...,  # shape of a[:, None] + b
    "f06": ...,  # shape of a + b[:, None]
    "f07": ...,  # shape of a[:, None] + b[:, None]

    # add_time_bias. tokens = np.zeros((1, 2, 2)), time_bias = np.array([1., 2.]).
    "f08": ...,  # (tokens + time_bias).tolist()            nested list, 1 x 2 x 2
    "f09": ...,  # (tokens + time_bias[:, None]).tolist()   nested list, 1 x 2 x 2

    # length_mask. lengths has shape (4,).
    "f10": ...,  # shape of np.arange(6) < lengths
    "f11": ...,  # shape of np.arange(6) < lengths[:, None]
    "f12": ...,  # shape of np.arange(4) < lengths

    # pair_mask. valid has shape (2, 3).
    "f13": ...,  # shape of valid[:, :, None] & valid[:, None, :]
    "f14": ...,  # shape of valid[:, None] & valid

    # Beyond the five functions.
    "f15": ...,  # pred has shape (100, 1), y has shape (100,): shape of pred - y
    "f16": ...,  # A (1000, 64), B (2000, 64): number of elements in A[:, None, :] - B[None, :, :]   an int
    "f17": ...,  # x = np.zeros(3);      x += np.ones((2, 3))   shape of x afterwards, or "error"
    "f18": ...,  # x = np.zeros((2, 3)); x += np.ones(3)        shape of x afterwards, or "error"
}
