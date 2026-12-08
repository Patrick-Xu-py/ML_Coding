from itertools import groupby
from operator import itemgetter


def ranked_ap(labels, total_relevant):
    if not total_relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, label in enumerate(labels, start=1):
        if label:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / total_relevant


def score_ap(labels, scores):
    positives = sum(labels)
    if not positives:
        return 0.0
    by_score = itemgetter(0)
    ranked = sorted(zip(scores, labels), key=by_score, reverse=True)
    seen = hits = 0
    ap = 0.0
    for _, group in groupby(ranked, key=by_score):
        new_hits = 0
        for _, label in group:
            seen += 1
            new_hits += label
        hits += new_hits
        ap += (new_hits / positives) * (hits / seen)
    return ap
