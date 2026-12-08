import numpy as np


def test_negative_scores_and_ties(sol):
    scores = np.array([[10., -2., -5.], [-9., 4., 4.], [5., -8., 7.]])
    valid = np.array([[False, True, True], [True, True, True], [True, False, True]])
    cols, values = sol.best_valid(scores, valid)
    assert np.issubdtype(np.asarray(cols).dtype, np.integer)
    np.testing.assert_equal(cols, [1, 1, 2])
    np.testing.assert_equal(values, [-2., 4., 7.])


def test_empty_candidate_mask_and_single_column(sol):
    cols, values = sol.best_valid(np.array([[2.], [-9.]]), np.array([[False], [True]]))
    np.testing.assert_equal(cols, [-1, 0])
    np.testing.assert_equal(values, [-np.inf, -9.])
