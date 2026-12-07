import math
import random
import time
from collections import Counter

from _t import close

CORPUS = [
    "the quick brown fox jumps over the lazy dog".split(),
    "the fox".split(),
    "a quick quick quick quick fox".split(),
    "dogs and cats and more dogs".split(),
    "the lazy lazy dog sleeps all day long under the old oak tree".split(),
]


def _score(corpus, query, doc_id, k1=1.5, b=0.75):
    n = len(corpus)
    avgdl = sum(len(d) for d in corpus) / n
    doc = corpus[doc_id]
    tf = Counter(doc)
    total = 0.0
    for t in set(query):
        df = sum(1 for d in corpus if t in d)
        if df == 0 or tf[t] == 0:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        total += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(doc) / avgdl))
    return total


def test_idf(sol):
    bm = sol.BM25(CORPUS)
    close(bm.idf("fox"), math.log(1 + (5 - 3 + 0.5) / (3 + 0.5)), "idf('fox'), df = 3 of 5")
    close(bm.idf("oak"), math.log(1 + (5 - 1 + 0.5) / (1 + 0.5)), "idf('oak'), df = 1 of 5")
    close(bm.idf("zebra"), 0.0, "idf of an unseen term")
    assert bm.idf("the") > 0, "this IDF variant is always positive, even for very common terms"
    assert bm.idf("oak") > bm.idf("fox"), "rarer terms must have higher idf"


def test_score_hand_example(sol):
    bm = sol.BM25(CORPUS)
    for q in (["fox"], ["quick", "fox"], ["lazy", "dog", "oak"], ["dogs"]):
        for doc_id in range(len(CORPUS)):
            close(bm.score(q, doc_id), _score(CORPUS, q, doc_id), "score(%s, doc %d)" % (q, doc_id))


def test_score_edge_cases(sol):
    bm = sol.BM25(CORPUS)
    close(bm.score(["zebra"], 0), 0.0, "unseen term")
    close(bm.score([], 0), 0.0, "empty query")
    close(bm.score(["fox", "fox", "fox"], 1), bm.score(["fox"], 1), "duplicate query terms must not count twice")
    close(bm.score(["fox", "zebra"], 1), bm.score(["fox"], 1), "unseen terms contribute 0")


def test_params(sol):
    for k1, b in ((1.2, 0.0), (0.0, 0.75), (2.0, 1.0)):
        bm = sol.BM25(CORPUS, k1=k1, b=b)
        close(bm.score(["quick", "lazy"], 2), _score(CORPUS, ["quick", "lazy"], 2, k1, b), "score with k1=%s b=%s" % (k1, b))
        close(bm.score(["quick", "lazy"], 4), _score(CORPUS, ["quick", "lazy"], 4, k1, b), "score with k1=%s b=%s" % (k1, b))


def test_search(sol):
    bm = sol.BM25(CORPUS)
    res = bm.search(["quick", "fox"], k=10)
    want = sorted(((d, _score(CORPUS, ["quick", "fox"], d)) for d in range(5)), key=lambda x: (-x[1], x[0]))
    want = [(d, s) for d, s in want if s > 0]
    assert [d for d, _ in res] == [d for d, _ in want], "order: expected %s, got %s" % ([d for d, _ in want], [d for d, _ in res])
    close([s for _, s in res], [s for _, s in want], "scores returned by search")
    assert len(bm.search(["quick", "fox"], k=2)) == 2, "k=2 should return 2 results"
    dup = bm.search(["fox", "quick", "fox", "fox"], k=10)
    close([s for _, s in dup], [s for _, s in want], "search: duplicate query terms must not count twice")
    assert bm.search(["zebra"], k=5) == [], "no matching doc -> empty list (do not return zero-score docs)"
    assert bm.search([], k=5) == [], "empty query -> empty list"


def test_search_tie_break(sol):
    corpus = [["a", "b"], ["b", "a"], ["c", "c"], ["a", "b"]]
    res = sol.BM25(corpus).search(["a"], k=10)
    assert [d for d, _ in res] == [0, 1, 3], "equal scores: smaller doc_id first; expected [0, 1, 3], got %s" % [d for d, _ in res]


def test_search_uses_inverted_index(sol):
    rnd = random.Random(0)
    vocab = ["w%d" % i for i in range(20000)]
    corpus = [[rnd.choice(vocab) for _ in range(rnd.randint(20, 60))] for _ in range(20000)]
    bm = sol.BM25(corpus)
    queries = [[rnd.choice(vocab) for _ in range(3)] for _ in range(300)]
    t0 = time.perf_counter()
    results = [bm.search(q, k=10) for q in queries]
    dt = time.perf_counter() - t0
    assert dt < 1.5, "300 searches over 20k docs took %.1fs -- search should only touch the postings of the query terms" % dt
    q = queries[0]
    for d, s in results[0]:
        close(s, _score(corpus, q, d), "score of doc %d in the large corpus" % d)
