import math

import torch
import torch.nn.functional as F
from _t import close, finite


def _naive(q, cands, temperature):
    """Row-by-row reference: label of query i is candidate i."""
    qn, cn = F.normalize(q.double(), dim=-1), F.normalize(cands.double(), dim=-1)
    total = 0.0
    for i in range(q.shape[0]):
        sims = [float(qn[i] @ cn[j]) / temperature for j in range(cands.shape[0])]
        m = max(sims)
        lse = m + math.log(sum(math.exp(s - m) for s in sims))
        total += lse - sims[i]
    return total / q.shape[0]


def test_info_nce_value(sol):
    torch.manual_seed(0)
    q, d = torch.randn(6, 16), torch.randn(6, 16)
    loss = sol.info_nce(q, d, temperature=0.05)
    assert torch.is_tensor(loss) and loss.dim() == 0, "return a scalar tensor"
    close(loss, _naive(q, d, 0.05), "info_nce (temperature 0.05)", rtol=1e-4)
    close(sol.info_nce(q, d, temperature=1.0), _naive(q, d, 1.0), "info_nce (temperature 1.0)", rtol=1e-4)


def test_info_nce_sanity(sol):
    torch.manual_seed(1)
    same = torch.randn(1, 8).repeat(5, 1)
    close(sol.info_nce(same, same), math.log(5), "all embeddings identical -> loss = log(B)", rtol=1e-4)
    eye = torch.eye(8)
    loss = sol.info_nce(eye, eye, temperature=0.05)
    close(loss, math.log(1 + 7 * math.exp(-20.0)), "perfectly aligned orthogonal pairs", atol=1e-6)
    q, d = torch.randn(6, 16), torch.randn(6, 16)
    close(sol.info_nce(q * 7.0, d * 0.01), sol.info_nce(q, d), "loss must not depend on vector norms (normalize first)", rtol=1e-4)
    shuffled = sol.info_nce(eye, eye[torch.tensor([1, 2, 3, 4, 5, 6, 7, 0])])
    assert shuffled > 10, "misaligned pairs should give a large loss, got %.3f" % float(shuffled)


def test_info_nce_is_stable_and_differentiable(sol):
    torch.manual_seed(2)
    q = torch.randn(4, 8, requires_grad=True)
    d = torch.randn(4, 8, requires_grad=True)
    loss = sol.info_nce(q, d, temperature=0.001)       # logits up to +-1000
    finite(loss, "loss at temperature 0.001")
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all(), "gradient w.r.t. q is missing or not finite"
    assert d.grad is not None and d.grad.abs().sum() > 0, "no gradient reached d"


def test_symmetric(sol):
    torch.manual_seed(3)
    q, d = torch.randn(5, 12), torch.randn(5, 12)
    want = 0.5 * (_naive(q, d, 0.1) + _naive(d, q, 0.1))
    close(sol.symmetric_info_nce(q, d, temperature=0.1), want, "symmetric loss", rtol=1e-4)
    a, b = sol.symmetric_info_nce(q, d, 0.1), sol.symmetric_info_nce(d, q, 0.1)
    close(a, b, "symmetric loss must not change when q and d are swapped", rtol=1e-5)


def test_hard_negatives(sol):
    torch.manual_seed(4)
    B, H, D = 4, 3, 10
    q, d_pos, d_neg = torch.randn(B, D), torch.randn(B, D), torch.randn(B, H, D)
    cands = torch.cat([d_pos, d_neg.reshape(B * H, D)], dim=0)
    loss = sol.info_nce_hard_negatives(q, d_pos, d_neg, temperature=0.1)
    close(loss, _naive(q, cands, 0.1), "loss over B + B*H candidates", rtol=1e-4)
    plain = sol.info_nce(q, d_pos, temperature=0.1)
    assert loss > plain, "adding negatives can only increase the loss (%.4f vs %.4f without)" % (float(loss), float(plain))
    close(sol.info_nce_hard_negatives(q, d_pos, d_neg[:, :0], 0.1), plain, "H = 0 must reduce to plain info_nce", rtol=1e-5)
