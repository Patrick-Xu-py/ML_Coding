import numpy as np


def test_each_row_has_its_own_distribution(sol):
    x = np.log([[1., 2., 1.], [6., 1., 3.]])
    np.testing.assert_allclose(sol.row_softmax(x), [[.25, .5, .25], [.6, .1, .3]])


def test_extreme_logits_stay_finite(sol):
    x = np.array([[1000., 1000.], [-2000., -2000.]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        np.testing.assert_allclose(sol.row_softmax(x), np.full((2, 2), .5))


def test_one_class(sol):
    np.testing.assert_equal(sol.row_softmax(np.array([[10.], [-4.]])), np.ones((2, 1)))
