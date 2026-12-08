import numpy as np


def test_rectangular_feature_matrix(sol):
    x = np.array([[4., 6., 9.], [2., 8., 5.]])
    offsets = np.array([1., 2., 3.])
    weights = np.array([2., 0.5])
    originals = [a.copy() for a in (x, offsets, weights)]
    np.testing.assert_equal(sol.calibrate(x, offsets, weights), [[6., 8., 12.], [.5, 3., 1.]])
    for actual, original in zip((x, offsets, weights), originals):
        np.testing.assert_equal(actual, original)


def test_square_shape_catches_column_scaling(sol):
    np.testing.assert_equal(sol.calibrate(np.ones((2, 2)), np.zeros(2), np.array([2., 7.])),
                            [[2., 2.], [7., 7.]])


def test_one_feature_preserves_axis(sol):
    np.testing.assert_equal(sol.calibrate(np.array([[8], [3]]), np.array([1]), np.array([2, 4])), [[14], [8]])
