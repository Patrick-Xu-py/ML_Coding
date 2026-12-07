"""05 · Ranking metrics -- see problem.md. Ranks are 1-based."""
import math


def recall_at_k(ranked, relevant, k):
    """ranked: list of ids (best first); relevant: set of ids -> float."""
    raise NotImplementedError


def mrr(ranked_lists, relevant_sets):
    """One ranked list and one relevant set per query -> mean reciprocal rank."""
    raise NotImplementedError


def average_precision(ranked, relevant):
    """AP of a single ranked list -> float."""
    raise NotImplementedError


def dcg_at_k(gains, k):
    """gains: graded relevance in ranked order -> sum (2^g - 1) / log2(i + 1), i = 1..k."""
    raise NotImplementedError


def ndcg_at_k(ranked, relevance, k):
    """ranked: list of ids; relevance: dict id -> grade (missing = 0) -> float in [0, 1]."""
    raise NotImplementedError
