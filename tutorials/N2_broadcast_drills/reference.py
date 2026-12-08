import numpy as np

PREDICT = {
    "p01": (3, 4),        # (3, 4) over (1, 4)
    "p02": "error",       # 4 meets 3
    "p03": (3, 4),        # the 1 stretches across 4 columns
    "p04": (3, 4),        # both operands stretch
    "p05": (5, 5),        # (1, 5) over (5, 1): the silent (N, N) bug
    "p06": (2, 3, 4),     # missing leading axis counts as 1
    "p07": "error",       # 4 meets 3
    "p08": (2, 3, 4),
    "p09": (6, 7, 5),
    "p10": (4, 4),        # runs, and the vector lines up with the columns
    "p11": (3,),
    "p12": (8, 7, 6, 5),  # (8, 1, 6, 1) over (1, 7, 1, 5)
}


def center_rows(X):
    # (N, D) - (N, 1)
    return X - X.mean(axis=1, keepdims=True)


def outer_sum(a, b):
    # (N, 1) + (1, M)
    return a[:, None] + b[None, :]


def add_time_bias(tokens, time_bias):
    # (B, T, D) + (T, 1)
    return tokens + time_bias[:, None]


def length_mask(lengths, T):
    # (1, T) < (B, 1)
    return np.arange(T)[None, :] < lengths[:, None]


def pair_mask(valid):
    # (B, T, 1) & (B, 1, T)
    return valid[:, :, None] & valid[:, None, :]


FOLLOWUP = {
    "f01": (5,),
    "f02": (5, 1),
    "f03": "error",                        # (5, 3) over (5,): 3 meets 5
    "f04": [[-1.0, -12.0], [8.0, 5.0]],    # row means [2, 15] were subtracted from the columns
    "f05": (3, 4),
    "f06": (4, 3),
    "f07": "error",                        # (3, 1) over (4, 1): 3 meets 4
    "f08": [[[1.0, 2.0], [1.0, 2.0]]],     # the bias varied along D, not T
    "f09": [[[1.0, 1.0], [2.0, 2.0]]],
    "f10": "error",                        # 6 meets 4
    "f11": (4, 6),
    "f12": (4,),                           # runs, but compares element by element
    "f13": (2, 3, 3),
    "f14": (2, 2, 3),                      # (2, 1, 3) over (1, 2, 3): runs with the wrong shape
    "f15": (100, 100),
    "f16": 128000000,                      # 1000 * 2000 * 64, about 1 GB of float64
    "f17": "error",                        # an in-place result must fit the existing shape of x
    "f18": (2, 3),
}
