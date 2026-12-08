import numpy as np


def _loop(img, p):
    H, W = img.shape
    return np.array([img[i:i + p, j:j + p].reshape(-1) for i in range(0, H, p) for j in range(0, W, p)])


def test_four_by_four_image(sol):
    img = np.arange(16).reshape(4, 4)
    out = np.asarray(sol.to_patches(img, 2))
    assert out.shape == (4, 4), "expected shape (4, 4), got %s" % (out.shape,)
    assert out.tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]], \
        "each row should hold one 2 x 2 patch; got %s" % out.tolist()


def test_rectangular_image(sol):
    img = np.arange(12).reshape(2, 6)
    np.testing.assert_equal(sol.to_patches(img, 2), [[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]])
    rng = np.random.default_rng(0)
    img = rng.normal(size=(6, 9))
    np.testing.assert_equal(sol.to_patches(img, 3), _loop(img, 3))


def test_patch_of_one_pixel_and_of_whole_image(sol):
    img = np.arange(6).reshape(2, 3)
    np.testing.assert_equal(sol.to_patches(img, 1), np.arange(6).reshape(6, 1))
    sq = np.arange(9).reshape(3, 3)
    np.testing.assert_equal(sol.to_patches(sq, 3), np.arange(9).reshape(1, 9))
