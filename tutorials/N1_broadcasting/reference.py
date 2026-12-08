import numpy as np


def calibrate(x, offsets, weights):
    return (x - offsets) * weights[:, None]
