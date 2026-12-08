import numpy as np


def test_matches_log_of_known_probabilities(sol):
    x = np.log([[1., 2., 1.], [6., 1., 3.]])
    before = x.copy()
    np.testing.assert_allclose(sol.log_softmax(x), np.log([[.25, .5, .25], [.6, .1, .3]]))
    assert np.array_equal(x, before), "do not modify the input"


def test_extreme_logits_stay_exact(sol):
    x = np.array([[1000., 1000.], [0., -2000.], [-3000., -3000.]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        out = np.asarray(sol.log_softmax(x))
    half = -np.log(2.)
    np.testing.assert_allclose(out, [[half, half], [0., -2000.], [half, half]], atol=1e-12)


def test_adding_a_constant_to_a_row_changes_nothing(sol):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 6))
    shift = np.array([[123.], [-45.], [0.], [700.]])
    np.testing.assert_allclose(sol.log_softmax(x + shift), sol.log_softmax(x), atol=1e-9)


def test_one_class(sol):
    out = np.asarray(sol.log_softmax(np.array([[10.], [-4.]])))
    assert out.shape == (2, 1), "expected shape (2, 1), got %s" % (out.shape,)
    np.testing.assert_allclose(out, np.zeros((2, 1)), atol=1e-12)
