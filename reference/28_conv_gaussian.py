import numpy as np


def conv2d(x, weight, bias, stride=1, padding=0):
    padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[-2:], axis=(-2, -1))
    patches = patches[:, :, ::stride, ::stride]
    return np.einsum("nchwuv,ocuv->nohw", patches, weight) + bias[None, :, None, None]


def gaussian_kernel(size, sigma):
    coords = np.arange(size) - size // 2
    g = np.exp(-0.5 * (coords / sigma) ** 2)
    kernel = np.outer(g, g)
    return kernel / kernel.sum()


def gaussian_blur(image, size, sigma):
    kernel = gaussian_kernel(size, sigma)
    out = conv2d(image[None, None], kernel[None, None], np.zeros(1), padding=size // 2)
    return out[0, 0]
