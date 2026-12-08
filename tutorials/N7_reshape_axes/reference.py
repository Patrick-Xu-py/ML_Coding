import numpy as np


def to_patches(img, p):
    H, W = img.shape
    x = img.reshape(H // p, p, W // p, p)      # (patch row, row in patch, patch col, col in patch)
    x = x.transpose(0, 2, 1, 3)                # (patch row, patch col, row in patch, col in patch)
    return x.reshape(-1, p * p)
