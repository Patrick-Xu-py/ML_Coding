import math

import torch


def test_adjacent_pairs_and_frequencies(sol):
    x = torch.tensor([[[[3., 4., 1., -2.], [1., 0., 0., 2.]]]], dtype=torch.float64)
    out = sol.apply_rope(x, torch.tensor([0, 5]), base=100.)
    want = x.clone()
    want[0, 0, 1] = x.new_tensor([math.cos(5), math.sin(5), -2*math.sin(.5), 2*math.cos(.5)])
    torch.testing.assert_close(out, want)


def test_batched_positions_and_head_broadcast(sol):
    x = torch.arange(144, dtype=torch.float32).reshape(2, 3, 4, 6) / 13
    positions = torch.tensor([[0, 2, 3, 7], [6, 8, 10, 11]])
    want = torch.empty_like(x)
    for b in range(2):
        for t, p in enumerate(positions[b].tolist()):
            for j in range(0, 6, 2):
                angle = p * 10000 ** (-j / 6)
                a, z = x[b, :, t, j], x[b, :, t, j+1]
                want[b, :, t, j] = a * math.cos(angle) - z * math.sin(angle)
                want[b, :, t, j+1] = a * math.sin(angle) + z * math.cos(angle)
    torch.testing.assert_close(sol.apply_rope(x, positions), want)


def test_relative_position_and_gradient(sol):
    g = torch.Generator().manual_seed(14)
    q = torch.randn(2, 3, 4, 8, generator=g, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 3, 4, 8, generator=g, dtype=torch.float64)
    pos = torch.arange(4)
    def scores(p):
        return sol.apply_rope(q, p) @ sol.apply_rope(k, p).transpose(-2, -1)
    torch.testing.assert_close(scores(pos), scores(pos + 23))
    loss = sol.apply_rope(q, pos).square().sum()
    torch.testing.assert_close(torch.autograd.grad(loss, q)[0], 2 * q)
