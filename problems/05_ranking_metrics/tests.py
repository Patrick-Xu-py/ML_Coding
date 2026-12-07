import math

from _t import close

RANKED = ["d3", "d1", "d7", "d2", "d5"]
REL = {"d1", "d2", "d9"}


def test_recall_at_k(sol):
    close(sol.recall_at_k(RANKED, REL, 1), 0.0, "recall@1")
    close(sol.recall_at_k(RANKED, REL, 2), 1 / 3, "recall@2")
    close(sol.recall_at_k(RANKED, REL, 5), 2 / 3, "recall@5")
    close(sol.recall_at_k(RANKED, REL, 100), 2 / 3, "recall@100 (k larger than the list)")
    close(sol.recall_at_k(RANKED, set(), 3), 0.0, "recall with no relevant docs")


def test_mrr(sol):
    lists = [RANKED, ["a", "b", "c"], ["x", "y"], ["p", "q", "r"]]
    rels = [REL, {"a"}, {"z"}, {"r", "q"}]
    close(sol.mrr(lists, rels), (1 / 2 + 1 + 0 + 1 / 2) / 4, "mrr (first relevant doc only; 0 when none is retrieved)")


def test_average_precision(sol):
    close(sol.average_precision(RANKED, REL), (1 / 2 + 2 / 4) / 3, "AP (divide by |relevant|, not by #hits)")
    close(sol.average_precision(["a", "b", "c"], {"a", "b", "c"}), 1.0, "AP of a perfect ranking")
    close(sol.average_precision(["x", "a"], {"a"}), 0.5, "AP")
    close(sol.average_precision(["x", "y"], {"a"}), 0.0, "AP with nothing retrieved")
    close(sol.average_precision(["x", "y"], set()), 0.0, "AP with no relevant docs")


def test_dcg(sol):
    gains = [3, 2, 3, 0, 1, 2]
    want = 7 + 3 / math.log2(3) + 7 / 2 + 0 + 1 / math.log2(6) + 3 / math.log2(7)
    close(sol.dcg_at_k(gains, 6), want, "DCG@6")
    close(sol.dcg_at_k(gains, 2), 7 + 3 / math.log2(3), "DCG@2")
    close(sol.dcg_at_k(gains, 50), want, "DCG@50 (k larger than the list)")
    close(sol.dcg_at_k([], 5), 0.0, "DCG of an empty list")


def test_ndcg(sol):
    relevance = {"a": 3, "b": 2, "c": 3, "d": 0, "e": 1, "f": 2}
    ranked = ["a", "b", "c", "d", "e", "f"]
    dcg = 7 + 3 / math.log2(3) + 7 / 2 + 0 + 1 / math.log2(6) + 3 / math.log2(7)
    idcg = 7 + 7 / math.log2(3) + 3 / 2 + 3 / math.log2(5) + 1 / math.log2(6) + 0
    close(sol.ndcg_at_k(ranked, relevance, 6), dcg / idcg, "NDCG@6")
    close(sol.ndcg_at_k(["a", "c", "b", "f", "e", "d"], relevance, 6), 1.0, "NDCG of the ideal ranking")
    close(sol.ndcg_at_k(["c", "a", "f", "b"], relevance, 3), 1.0, "ties in grade: any order of equal grades is ideal")


def test_ndcg_edge_cases(sol):
    relevance = {"a": 3, "b": 2, "c": 1}
    # unjudged doc "zzz" counts as grade 0; ideal uses ALL judged docs, not just the retrieved ones
    got = sol.ndcg_at_k(["zzz", "b"], relevance, 2)
    want = (0 + 3 / math.log2(3)) / (7 + 3 / math.log2(3))
    close(got, want, "NDCG@2 with an unjudged doc and a missed relevant doc (ideal = best possible from all judged docs)")
    close(sol.ndcg_at_k(["a", "b"], {"a": 0, "b": 0}, 2), 0.0, "NDCG when nothing is relevant (IDCG = 0)")
    close(sol.ndcg_at_k(["a", "b"], {}, 2), 0.0, "NDCG with no judgments")
