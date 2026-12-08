import numpy as np


def test_every_pair_uses_matching_coordinates(sol):
    pts = np.array([[1., 2.], [4., -1.]])
    centers = np.array([[0., 0.], [1., 2.], [-2., 3.]])
    np.testing.assert_equal(sol.pairwise_l1(pts, centers), [[3., 0., 4.], [5., 6., 10.]])


def test_single_pair_keeps_both_axes(sol):
    np.testing.assert_equal(sol.pairwise_l1(np.array([[1., 4.]]), np.array([[4., 1.]])), [[6.]])
