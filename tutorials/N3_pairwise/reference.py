import numpy as np


def pairwise_l1(points, centers):
    delta = points[:, None, :] - centers[None, :, :]
    return np.abs(delta).sum(axis=-1)
