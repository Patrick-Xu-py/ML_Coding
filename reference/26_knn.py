import numpy as np


def knn_predict(X, y, queries, k):
    distances = ((queries[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1)
    output = np.empty(len(queries), dtype=y.dtype)
    for i, row in enumerate(distances):
        cutoff = np.partition(row, k - 1)[k - 1]
        closer = np.flatnonzero(row < cutoff)
        tied = np.flatnonzero(row == cutoff)[:k - len(closer)]
        labels, counts = np.unique(y[np.concatenate((closer, tied))], return_counts=True)
        output[i] = labels[counts.argmax()]
    return output
