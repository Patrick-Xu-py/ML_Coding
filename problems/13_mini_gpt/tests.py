import torch
import torch.nn.functional as F
from _t import close, finite, shape

V, BLOCK = 12, 16


def _model(sol, seed=0, **kw):
    torch.manual_seed(seed)
    args = dict(vocab_size=V, block_size=BLOCK, n_layer=2, n_head=2, d_model=64)
    args.update(kw)
    return sol.MiniGPT(**args)


def test_forward_shapes(sol):
    m = _model(sol)
    idx = torch.randint(0, V, (3, 10))
    out = m(idx)
    assert isinstance(out, tuple) and len(out) == 2, "forward should return (logits, loss)"
    logits, loss = out
    shape(logits, (3, 10, V), "logits")
    finite(logits, "logits")
    assert loss is None, "loss should be None when targets is None"
    logits, _ = m(torch.randint(0, V, (2, BLOCK)))
    shape(logits, (2, BLOCK, V), "logits at T == block_size")
    logits, _ = m(torch.randint(0, V, (1, 1)))
    shape(logits, (1, 1, V), "logits at T == 1")


def test_loss(sol):
    m = _model(sol)
    idx, targets = torch.randint(0, V, (4, 9)), torch.randint(0, V, (4, 9))
    logits, loss = m(idx, targets)
    assert torch.is_tensor(loss) and loss.dim() == 0, "loss should be a scalar tensor"
    want = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
    close(loss, want, "loss = mean cross-entropy over all B*T positions")
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, "these parameters received no gradient (unused modules?): %s" % missing[:5]


def test_causality(sol):
    m = _model(sol).eval()
    a = torch.randint(0, V, (2, 12))
    b = a.clone()
    b[:, 7:] = (a[:, 7:] + 1) % V                      # change the future
    with torch.no_grad():
        la, lb = m(a)[0], m(b)[0]
    close(lb[:, :7], la[:, :7], "logits at positions 0-6 changed when tokens 7+ changed: the model sees the future", atol=1e-5)
    assert (la[:, 7:] - lb[:, 7:]).abs().max() > 1e-4, "logits after position 7 should depend on the changed tokens"


def test_uses_positions(sol):
    m = _model(sol, n_layer=1).eval()
    a = torch.tensor([[1, 2, 3, 4, 5]])
    b = torch.tensor([[2, 1, 4, 3, 5]])               # same tokens before the last one, different order
    with torch.no_grad():
        la, lb = m(a)[0][0, -1], m(b)[0][0, -1]
    assert (la - lb).abs().max() > 1e-4, "reordering the context did not change the prediction: positional embeddings are missing"


def test_depth_adds_parameters(sol):
    n1 = sum(p.numel() for p in _model(sol, n_layer=1).parameters())
    n3 = sum(p.numel() for p in _model(sol, n_layer=3).parameters())
    assert n3 > n1, "n_layer=3 should have more parameters than n_layer=1 (use nn.ModuleList so the blocks are registered)"
    per_block = (n3 - n1) / 2
    assert 45000 < per_block < 56000, "a block with d_model=64 should have about 50k parameters, yours has %d" % per_block


def test_learns_and_generates(sol):
    m = _model(sol)
    seq = torch.arange(400) % 10                       # 0 1 2 ... 9 0 1 2 ...  (tokens 10, 11 unused)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    m.train()
    first = last = None
    for step in range(300):
        starts = torch.randint(0, len(seq) - BLOCK - 1, (32,), generator=g)
        x = torch.stack([seq[s:s + BLOCK] for s in starts])
        y = torch.stack([seq[s + 1:s + BLOCK + 1] for s in starts])
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    assert first > 1.5, "initial loss %.2f is suspiciously low for an untrained model (ln 12 = 2.48): leaking the target?" % first
    assert last < 0.1, "loss after 300 steps is %.3f (expected < 0.1 on a deterministic sequence)" % last
    m.eval()
    out = m.generate(torch.tensor([[0, 1, 2], [7, 8, 9]]), max_new_tokens=6)
    shape(out, (2, 9), "generated ids")
    assert out.tolist() == [[0, 1, 2, 3, 4, 5, 6, 7, 8], [7, 8, 9, 0, 1, 2, 3, 4, 5]], "greedy continuation is wrong: %s" % out.tolist()
    long = m.generate(torch.tensor([[5, 6, 7]]), max_new_tokens=BLOCK + 10)      # grows past block_size
    shape(long, (1, 3 + BLOCK + 10), "generated ids beyond block_size")
    assert long[0].tolist() == [(5 + i) % 10 for i in range(3 + BLOCK + 10)], "generation past block_size is wrong (crop the context to the last block_size tokens)"
