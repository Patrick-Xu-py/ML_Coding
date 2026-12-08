import numpy as np


def test_kernel_orientation(sol):
    x = np.array([[[[1., 3., 2.]]]])
    w = np.array([[[[-1., 1.]]]])
    np.testing.assert_allclose(sol.conv2d(x, w, np.zeros(1)), [[[[2., -1.]]]])


def test_channels_stride_and_padding(sol):
    rng = np.random.default_rng(28)
    x = rng.normal(size=(2, 3, 5, 6))
    w, b = rng.normal(size=(4, 3, 2, 3)), rng.normal(size=4)
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    want = np.empty((2, 4, 3, 3))
    for n, o, i, j in np.ndindex(want.shape):
        patch = padded[n, :, 2*i:2*i+2, 2*j:2*j+3]
        want[n, o, i, j] = (patch * w[o]).sum() + b[o]
    np.testing.assert_allclose(sol.conv2d(x, w, b, stride=2, padding=1), want)


def test_gaussian_and_zero_padded_edges(sol):
    y, x = np.mgrid[-2:3, -2:3]
    want = np.exp(-(x*x + y*y) / (2 * 1.4**2))
    want /= want.sum()
    np.testing.assert_allclose(sol.gaussian_kernel(5, 1.4), want)
    impulse = np.zeros((5, 5))
    impulse[2, 2] = 1
    np.testing.assert_allclose(sol.gaussian_blur(impulse, 5, 1.4), want)
    ones = np.ones((6, 6))
    np.testing.assert_allclose(sol.gaussian_blur(ones, 5, 1.4)[0, 0], want[2:, 2:].sum())
    np.testing.assert_allclose(sol.gaussian_blur(ones, 1, 0.7), ones)
