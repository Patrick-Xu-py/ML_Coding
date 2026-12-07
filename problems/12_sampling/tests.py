import torch
import torch.nn.functional as F
from _t import close, shape

NEG_INF = float("-inf")
PROBS = torch.tensor([0.5, 0.3, 0.15, 0.05])


def _kept(filtered):
    return (filtered > NEG_INF).tolist()


def test_top_k(sol):
    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0, 4.0], [0.5, -1.0, 9.0, 0.0, 0.1]])
    keep = logits.clone()
    out = sol.top_k_filter(logits, 2)
    assert torch.equal(logits, keep), "do not modify the input logits in place"
    shape(out, (2, 5), "filtered logits")
    assert _kept(out) == [[False, True, False, False, True], [True, False, True, False, False]], "wrong tokens kept: %s" % _kept(out)
    assert torch.equal(out[out > NEG_INF], logits[out > NEG_INF]), "kept logits must keep their values"
    assert torch.equal(sol.top_k_filter(logits, 5), logits), "k == V keeps everything"
    assert torch.equal(sol.top_k_filter(logits, 99), logits), "k > V keeps everything (clamp k)"
    assert _kept(sol.top_k_filter(logits, 1)) == [[False, True, False, False, False], [False, False, True, False, False]], "k = 1 keeps only the argmax"


def test_top_p(sol):
    logits = PROBS.log()
    assert _kept(sol.top_p_filter(logits, 0.75)) == [True, True, False, False], "p=0.75 should keep {0.5, 0.3}"
    assert _kept(sol.top_p_filter(logits, 0.85)) == [True, True, True, False], "p=0.85 should keep {0.5, 0.3, 0.15}"
    assert _kept(sol.top_p_filter(logits, 0.4)) == [True, False, False, False], "p=0.4 should keep only the top token"
    assert _kept(sol.top_p_filter(logits, 1e-9)) == [True, False, False, False], "the most likely token is always kept"
    assert _kept(sol.top_p_filter(logits, 1.0)) == [True, True, True, True], "p=1.0 keeps everything"


def test_top_p_unsorted_and_batched(sol):
    perm = torch.tensor([2, 0, 3, 1])
    logits = torch.stack([PROBS.log()[perm], PROBS.log()]) + 3.0     # unnormalized, row 0 not sorted
    keep = logits.clone()
    out = sol.top_p_filter(logits, 0.75)
    assert torch.equal(logits, keep), "do not modify the input logits in place"
    shape(out, (2, 4), "filtered logits")
    assert _kept(out) == [[False, True, False, True], [True, True, False, False]], \
        "row 0 is [0.15, 0.5, 0.05, 0.3] -> keep positions 1 and 3; got %s" % _kept(out)
    assert torch.equal(out[out > NEG_INF], logits[out > NEG_INF]), "kept logits must keep their values"


def test_sample_greedy(sol):
    torch.manual_seed(0)
    logits = torch.randn(8, 50)
    out = sol.sample_next(logits, temperature=0)
    shape(out, (8,), "sampled ids")
    assert out.dtype == torch.long, "token ids should be long, got %s" % out.dtype
    assert torch.equal(out, logits.argmax(dim=-1)), "temperature == 0 must return the argmax"


def _freq(sol, n=40000, **kw):
    g = torch.Generator().manual_seed(0)
    out = sol.sample_next(PROBS.log().repeat(n, 1), generator=g, **kw)
    return torch.bincount(out, minlength=4).float() / n


def test_sample_distribution(sol):
    close(_freq(sol), PROBS, "sampling frequencies at temperature 1", atol=0.012)
    close(_freq(sol, temperature=2.0), F.softmax(PROBS.log() / 2.0, dim=-1), "frequencies at temperature 2 (logits / T)", atol=0.012)
    close(_freq(sol, top_k=2), torch.tensor([0.625, 0.375, 0.0, 0.0]), "frequencies with top_k=2 (renormalized)", atol=0.012)
    close(_freq(sol, top_p=0.85), torch.tensor([0.5, 0.3, 0.15, 0.0]) / 0.95, "frequencies with top_p=0.85", atol=0.012)
    # temperature is applied BEFORE top-p: at T=2 the probs are ~[.37,.29,.20,.12], so p=0.75 keeps three tokens
    f = _freq(sol, temperature=2.0, top_p=0.75)
    assert f[2] > 0.1 and f[3] == 0, "temperature must be applied before top-p filtering; got frequencies %s" % f.tolist()


class _CountUp:
    """Fake model: the next token is always (last token + 1) % V."""

    def __init__(self, vocab=10):
        self.vocab = vocab
        self.calls = []
        self.grad_enabled = []

    def __call__(self, idx):
        self.calls.append(tuple(idx.shape))
        self.grad_enabled.append(torch.is_grad_enabled())
        return F.one_hot((idx + 1) % self.vocab, self.vocab).float() * 30.0


def test_generate_greedy(sol):
    model = _CountUp()
    idx = torch.tensor([[3, 4], [8, 9]])
    out = sol.generate(model, idx, max_new_tokens=5, temperature=0)
    shape(out, (2, 7), "generated ids")
    assert out.tolist() == [[3, 4, 5, 6, 7, 8, 9], [8, 9, 0, 1, 2, 3, 4]], "got %s" % out.tolist()
    assert idx.tolist() == [[3, 4], [8, 9]], "do not modify the prompt in place"
    assert model.calls == [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6)], \
        "the model should be called once per new token with the growing sequence; calls were %s" % model.calls


def test_generate_sampling(sol):
    model = _CountUp()
    g = torch.Generator().manual_seed(0)
    out = sol.generate(model, torch.tensor([[0]]), max_new_tokens=6, temperature=1.0, top_k=3, top_p=0.9, generator=g)
    assert out.tolist() == [[0, 1, 2, 3, 4, 5, 6]], "the fake model is near-deterministic, so sampling should count up; got %s" % out.tolist()
    assert not any(model.grad_enabled), "generate should run under torch.no_grad() (autograd was enabled while the model was called)"
