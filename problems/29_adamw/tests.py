import numpy as np


def test_decay_and_parameter_identity(sol):
    w, b = np.array([2.]), np.array([2.])
    opt = sol.AdamW({"w": w, "b": b}, lr=.1, weight_decay=.2, no_decay=("b",))
    opt.step({"w": np.zeros(1), "b": np.zeros(1)})
    np.testing.assert_allclose(w, [1.96])
    np.testing.assert_allclose(b, [2.])


def test_changing_gradients_and_bias_correction(sol):
    initial = np.array([2., -1.])
    w, want = initial.copy(), initial.copy()
    history = [np.array([1., -2.]), np.array([-3., 0.]), np.array([0., 4.])]
    opt = sol.AdamW({"w": w}, lr=.1, betas=(.4, .7), eps=.03, weight_decay=.2)
    for t, g in enumerate(history, 1):
        opt.step({"w": g})
        a = np.array([.4**i for i in reversed(range(t))])
        b = np.array([.7**i for i in reversed(range(t))])
        m = np.average(history[:t], axis=0, weights=a)
        v = np.average(np.square(history[:t]), axis=0, weights=b)
        want = .98 * want - .1 * m / (np.sqrt(v) + .03)
        np.testing.assert_allclose(w, want)


def test_schedule_boundaries(sol):
    for step, want in [(0, 0.), (1, .4), (2, .8), (5, .5), (8, .2)]:
        np.testing.assert_allclose(sol.lr_at(step, .8, 2, 8, .2), want)
    np.testing.assert_allclose(sol.lr_at(0, .8, 0, 8), .8)
