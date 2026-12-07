"""Small assertion helpers shared by all tests (messages are written to be read by a human)."""
import numpy as np


def to_np(x):
    if hasattr(x, "detach"):  # torch tensor
        return x.detach().cpu().numpy()
    return np.asarray(x)


def shape(x, expected, name="output"):
    got = tuple(x.shape) if hasattr(x, "shape") else None
    assert got == tuple(expected), "%s: expected shape %s, got %s" % (name, tuple(expected), got)


def finite(x, name="output"):
    g = to_np(x)
    assert np.all(np.isfinite(g)), "%s: contains NaN or inf" % name


def close(got, want, name="output", rtol=1e-5, atol=1e-6):
    assert got is not None, "%s: got None (did you forget to return?)" % name
    g = to_np(got).astype(np.float64)
    w = to_np(want).astype(np.float64)
    assert g.shape == w.shape, "%s: expected shape %s, got %s" % (name, w.shape, g.shape)
    if np.allclose(g, w, rtol=rtol, atol=atol):
        return
    if not np.all(np.isfinite(g)) and np.all(np.isfinite(w)):
        raise AssertionError("%s: contains NaN or inf" % name)
    err = np.abs(g - w)
    if err.ndim == 0:
        raise AssertionError("%s: got %.6g, expected %.6g" % (name, float(g), float(w)))
    idx = np.unravel_index(np.nanargmax(err), err.shape)
    raise AssertionError("%s: values differ, max abs error %.3g at index %s (got %.6g, expected %.6g)"
                         % (name, float(err[idx]), tuple(int(i) for i in idx), float(g[idx]), float(w[idx])))


def numeric_grad(f, x, eps=1e-5):
    """Central-difference gradient of scalar f() w.r.t. array x (x is perturbed in place)."""
    g = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return g
