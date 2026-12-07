"""Reference solution: 05 · Ranking metrics."""
import math


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr(ranked_lists, relevant_sets):
    total = 0.0
    for ranked, relevant in zip(ranked_lists, relevant_sets):
        for rank, doc in enumerate(ranked, start=1):
            if doc in relevant:
                total += 1.0 / rank
                break                      # only the first relevant doc counts
    return total / len(ranked_lists) if ranked_lists else 0.0


def average_precision(ranked, relevant):
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            hits += 1
            total += hits / rank           # precision@rank at each hit
    return total / len(relevant)           # relevant docs never retrieved contribute 0


def dcg_at_k(gains, k):
    return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gains[:k], start=1))


def ndcg_at_k(ranked, relevance, k):
    gains = [relevance.get(d, 0) for d in ranked]
    ideal = sorted(relevance.values(), reverse=True)     # best possible ordering of ALL judged docs
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0
