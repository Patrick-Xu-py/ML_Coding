def ranked_ap(labels, total_relevant):
    """Compute AP for a displayed ranking, including unretrieved positives in the denominator."""
    raise NotImplementedError


def score_ap(labels, scores):
    """Compute threshold-based AP for paired binary labels and finite model scores."""
    raise NotImplementedError
