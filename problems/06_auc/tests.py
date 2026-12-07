import time

import numpy as np
from _t import close


def _brute(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    diff = pos[:, None] - neg[None, :]
    return ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg))


def _raises_value_error(f, what):
    try:
        f()
    except (ValueError, NotImplementedError) as e:
        if isinstance(e, NotImplementedError):
            raise
        return
    except Exception as e:
        raise AssertionError("%s: expected ValueError, got %s" % (what, type(e).__name__))
    raise AssertionError("%s: expected ValueError, nothing was raised" % what)


def test_small_examples(sol):
    close(sol.roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])), 0.75, "auc")
    close(sol.roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])), 1.0, "perfect ranking")
    close(sol.roc_auc(np.array([1, 1, 0, 0]), np.array([0.1, 0.2, 0.3, 0.4])), 0.0, "perfectly wrong ranking")


def test_random_no_ties(sol):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=300)
    s = rng.normal(size=300) + y
    close(sol.roc_auc(y, s), _brute(y, s), "auc vs. brute-force pair counting")


def test_ties(sol):
    close(sol.roc_auc(np.array([0, 1]), np.array([0.5, 0.5])), 0.5, "one tied pair")
    close(sol.roc_auc(np.array([0, 1, 0, 1, 1, 0]), np.zeros(6)), 0.5, "all scores equal")
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=400)
    s = np.round(rng.normal(size=400) + y, 1)      # heavy ties
    close(sol.roc_auc(y, s), _brute(y, s), "auc with many tied scores (tied pos/neg pair = 1/2)")


def test_single_class_raises(sol):
    _raises_value_error(lambda: sol.roc_auc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])), "all-positive labels")
    _raises_value_error(lambda: sol.roc_auc(np.array([0, 0]), np.array([0.1, 0.2])), "all-negative labels")


def test_n_log_n(sol):
    rng = np.random.default_rng(2)
    n = 300000
    y = rng.integers(0, 2, size=n)
    s = rng.normal(size=n) + 0.5 * y
    t0 = time.perf_counter()
    auc = sol.roc_auc(y, s)
    dt = time.perf_counter() - t0
    assert dt < 3.0, "took %.1fs for N = 300k -- needs to be O(N log N), not pairwise" % dt
    close(auc, 0.6382, "auc on 300k samples", atol=5e-3)


def test_grouped_auc(sol):
    y = np.array([0, 1, 1,   1, 0,   1, 1,   0, 1, 0, 0])
    s = np.array([.2, .9, .1,  .3, .7,  .5, .6,  .1, .8, .4, .9])
    g = np.array([7, 7, 7,   3, 3,   5, 5,   9, 9, 9, 9])
    # group 7: auc 0.5 (n=3); group 3: 0.0 (n=2); group 5: single class, skipped; group 9: 2/3 (n=4)
    want = (3 * 0.5 + 2 * 0.0 + 4 * (2 / 3)) / 9
    close(sol.grouped_auc(y, s, g), want, "grouped auc (weights = group sizes, single-class group skipped)")
    perm = np.random.default_rng(3).permutation(len(y))
    close(sol.grouped_auc(y[perm], s[perm], g[perm]), want, "grouped auc must not depend on row order")
    _raises_value_error(lambda: sol.grouped_auc(np.array([1, 1, 0]), np.array([.1, .2, .3]), np.array([0, 0, 1])),
                        "no group has both classes")
