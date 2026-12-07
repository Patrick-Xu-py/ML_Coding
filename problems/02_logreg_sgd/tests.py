import warnings

import numpy as np
from _t import close, finite, numeric_grad, shape


def _blobs(n=400, d=2, seed=0, gap=2.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    X = rng.normal(size=(n, d)) + (2 * y[:, None] - 1) * gap
    return X, y


def test_sigmoid(sol):
    close(sol.sigmoid(np.array([0.0, 2.0, -2.0])), np.array([0.5, 0.88079708, 0.11920292]), "sigmoid")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an overflow RuntimeWarning fails this test
        try:
            out = sol.sigmoid(np.array([-1000.0, 1000.0, -40.0, 40.0]))
        except RuntimeWarning as w:
            raise AssertionError("sigmoid raised a RuntimeWarning for large |z|: %s" % w)
    finite(out, "sigmoid(+-1000)")
    close(out, np.array([0.0, 1.0, 4.248354e-18, 1.0]), "sigmoid at extremes", atol=1e-12)


def test_loss_value(sol):
    X, y = _blobs(50)
    loss, dw, db = sol.loss_and_grad(np.zeros(2), 0.0, X, y)
    close(loss, np.log(2.0), "loss at w = 0 should be log(2)")
    shape(np.asarray(dw), (2,), "dw")
    assert np.ndim(db) == 0, "db should be a scalar"


def test_grad_matches_numeric(sol):
    rng = np.random.default_rng(1)
    X, y = _blobs(60, d=3, seed=1, gap=0.5)
    w, b = rng.normal(size=3), np.array([0.3])
    for l2 in (0.0, 0.7):
        _, dw, db = sol.loss_and_grad(w, float(b[0]), X, y, l2)
        f = lambda: float(sol.loss_and_grad(w, float(b[0]), X, y, l2)[0])
        close(dw, numeric_grad(f, w), "dw (l2=%s)" % l2, rtol=1e-4, atol=1e-7)
        close(db, numeric_grad(f, b)[0], "db (l2=%s)" % l2, rtol=1e-4, atol=1e-7)


def test_loss_is_stable(sol):
    X = np.array([[100.0], [-100.0]])
    y = np.array([1, 0])
    loss, dw, db = sol.loss_and_grad(np.array([50.0]), 0.0, X, y)
    finite(np.array([loss, db]), "loss/db for a confidently-correct model")
    close(loss, 0.0, "loss for confidently-correct predictions", atol=1e-9)
    loss, _, _ = sol.loss_and_grad(np.array([-1.0]), 0.0, X, y)
    finite(np.array([loss]), "loss for confidently-wrong predictions (log(0) -> inf?)")
    close(loss, 100.0, "loss for confidently-wrong predictions", rtol=1e-6)


def test_fit_learns(sol):
    X, y = _blobs(400, seed=2)
    model = sol.LogisticRegression(lr=0.1, epochs=30, batch_size=32, seed=0)
    ret = model.fit(X, y)
    assert ret is model, "fit should return self"
    shape(np.asarray(model.w), (2,), "model.w")
    p = model.predict_proba(X)
    shape(p, (400,), "predict_proba")
    assert np.all((p >= 0) & (p <= 1)), "probabilities must be in [0, 1]"
    pred = np.asarray(model.predict(X))
    assert set(np.unique(pred).tolist()) <= {0, 1}, "predict should return 0/1"
    acc = (pred == y).mean()
    assert acc > 0.97, "train accuracy %.3f on well-separated blobs (expected > 0.97)" % acc
    loss, _, _ = sol.loss_and_grad(np.asarray(model.w), float(model.b), X, y)
    assert loss < 0.15, "train loss %.3f after 30 epochs (expected < 0.15)" % loss


def test_fit_learns_bias(sol):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 1)) + 5.0   # boundary at x = 5 needs a bias
    y = (X[:, 0] > 5.0).astype(int)
    model = sol.LogisticRegression(lr=0.5, epochs=300, batch_size=50).fit(X, y)
    acc = (np.asarray(model.predict(X)) == y).mean()
    assert acc > 0.9, "accuracy %.3f on data whose boundary is far from the origin -- is b being updated?" % acc


def test_l2_shrinks_weights(sol):
    X, y = _blobs(300, seed=4)
    free = sol.LogisticRegression(lr=0.1, epochs=40, l2=0.0).fit(X, y)
    reg = sol.LogisticRegression(lr=0.1, epochs=40, l2=1.0).fit(X, y)
    n_free, n_reg = np.linalg.norm(free.w), np.linalg.norm(reg.w)
    assert n_reg < 0.6 * n_free, "||w|| with l2=1.0 is %.3f vs %.3f without -- L2 should shrink it clearly" % (n_reg, n_free)
