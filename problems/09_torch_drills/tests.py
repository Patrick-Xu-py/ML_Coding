import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from _t import close, finite, shape


def test_causal_mask(sol):
    m = sol.causal_mask(4)
    shape(m, (4, 4), "mask")
    assert m.dtype == torch.bool, "mask should be a bool tensor, got %s" % m.dtype
    want = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    assert torch.equal(m, want), "expected lower-triangular True (row = query position, column = key position)"


def test_gather_label_logprobs(sol):
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 7)
    targets = torch.randint(0, 7, (3, 5))
    out = sol.gather_label_logprobs(logits, targets)
    shape(out, (3, 5), "log-probs")
    want = -F.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1), reduction="none").reshape(3, 5)
    close(out, want, "log p(target)")
    out = sol.gather_label_logprobs(torch.tensor([[[0.0, 5000.0]]]), torch.tensor([[0]]))
    finite(out, "log-probs for huge logits (use log_softmax, not log(softmax))")


def test_masked_mean_pool(sol):
    torch.manual_seed(1)
    h = torch.randn(3, 4, 6)
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    out = sol.masked_mean_pool(h, mask)
    shape(out, (3, 6), "pooled")
    finite(out, "pooled (row with empty mask must not give NaN)")
    close(out[0], h[0, :3].mean(dim=0), "row 0")
    close(out[1], h[1, 0], "row 1")
    close(out[2], torch.zeros(6), "row with empty mask")
    out_b = sol.masked_mean_pool(h, mask.bool())
    close(out_b, out, "a bool mask should work the same as a 0/1 mask")


def test_cosine_sim_matrix(sol):
    torch.manual_seed(2)
    a, b = torch.randn(5, 8) * 3, torch.randn(4, 8) * 0.1
    out = sol.cosine_sim_matrix(a, b)
    shape(out, (5, 4), "similarity matrix")
    want = torch.stack([torch.stack([F.cosine_similarity(x, y, dim=0) for y in b]) for x in a])
    close(out, want, "cosine similarities")
    close(torch.diagonal(sol.cosine_sim_matrix(a, a)), torch.ones(5), "self-similarity")


def test_pad_batch(sol):
    seqs = [torch.tensor([5, 6, 7]), torch.tensor([8]), torch.tensor([9, 10, 11, 12])]
    ids, mask = sol.pad_batch(seqs, pad_id=0)
    shape(ids, (3, 4), "ids")
    shape(mask, (3, 4), "mask")
    assert ids.dtype == torch.long, "ids should be long, got %s" % ids.dtype
    assert mask.dtype == torch.bool, "mask should be bool, got %s" % mask.dtype
    assert ids.tolist() == [[5, 6, 7, 0], [8, 0, 0, 0], [9, 10, 11, 12]], "got ids %s" % ids.tolist()
    assert mask.tolist() == [[True, True, True, False], [True, False, False, False], [True] * 4], "got mask %s" % mask.tolist()
    ids, mask = sol.pad_batch([torch.tensor([0, 0]), torch.tensor([0])], pad_id=-1)
    assert ids.tolist() == [[0, 0], [0, -1]], "pad_id=-1: got %s" % ids.tolist()
    assert mask.tolist() == [[True, True], [True, False]], "mask must come from lengths, not from ids != pad_id"


def test_train_step_matches_manual_sgd(sol):
    torch.manual_seed(3)
    model = nn.Linear(4, 1)
    x, y = torch.randn(16, 4), torch.randn(16, 1)
    ref = copy.deepcopy(model)
    for _ in range(2):                                  # two plain SGD steps by hand
        loss = F.mse_loss(ref(x), y)
        grads = torch.autograd.grad(loss, list(ref.parameters()))
        with torch.no_grad():
            for p, g in zip(ref.parameters(), grads):
                p -= 0.1 * g
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    l1 = sol.train_step(model, x, y, opt, F.mse_loss)
    l2 = sol.train_step(model, x, y, opt, F.mse_loss)
    assert isinstance(l1, float), "train_step should return a Python float (loss.item()), got %s" % type(l1).__name__
    assert l2 < l1, "loss should go down on the second step on the same batch"
    close(model.weight, ref.weight, "weights after 2 steps vs. manual SGD (gradients accumulating? missing zero_grad)")
    close(model.bias, ref.bias, "bias after 2 steps vs. manual SGD")


def test_train_step_learns(sol):
    torch.manual_seed(4)
    true_w = torch.tensor([[1.5, -2.0, 0.5]])
    x = torch.randn(256, 3)
    y = x @ true_w.T + 0.3
    model = nn.Linear(3, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = [sol.train_step(model, x, y, opt, F.mse_loss) for _ in range(300)]
    assert losses[-1] < 1e-3, "final loss %.4f after 300 Adam steps on a linear problem (expected < 1e-3)" % losses[-1]
