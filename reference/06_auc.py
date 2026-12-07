"""Reference solution: 06 · ROC AUC (and grouped AUC)."""
import numpy as np


def _average_ranks(scores):
    """1-based ranks in ascending order; tied scores share the mean of their ranks."""
    order = np.argsort(scores, kind="mergesort")
    _, first, counts = np.unique(scores[order], return_index=True, return_counts=True)
    group_rank = first + (counts + 1) / 2.0               # mean of ranks first+1 .. first+count
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.repeat(group_rank, counts)
    return ranks


def roc_auc(y_true, scores):
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC is undefined when only one class is present")
    ranks = _average_ranks(s)
    # Mann-Whitney U: number of (pos, neg) pairs ranked correctly, ties counted 1/2
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def grouped_auc(y_true, scores, groups):
    y, s, g = np.asarray(y_true), np.asarray(scores), np.asarray(groups)
    total, weight = 0.0, 0
    for gid in np.unique(g):
        m = g == gid
        if y[m].min() == y[m].max():       # single-class group: AUC undefined, skip
            continue
        total += m.sum() * roc_auc(y[m], s[m])
        weight += int(m.sum())
    if weight == 0:
        raise ValueError("no group contains both classes")
    return float(total / weight)
