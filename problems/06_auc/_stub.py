"""06 · ROC AUC (and grouped AUC) -- see problem.md."""
import numpy as np


def roc_auc(y_true, scores):
    """y_true (N,) in {0, 1}, scores (N,) -> float. O(N log N), ties count 1/2. ValueError if one class."""
    raise NotImplementedError


def grouped_auc(y_true, scores, groups):
    """Size-weighted mean of per-group AUC; single-class groups are skipped."""
    raise NotImplementedError
