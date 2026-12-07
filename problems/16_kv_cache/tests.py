import math

import torch


def inputs():
    g = torch.Generator().manual_seed(16)
    return tuple(torch.randn(2, 3, 7, 4, dtype=torch.float64, generator=g) for _ in range(3))


def full_attention(q, k, v):
    rows = []
    for t in range(q.size(-2)):
        scores = (q[:, :, t:t+1] * k[:, :, :t+1]).sum(-1) / math.sqrt(q.size(-1))
        rows.append((scores.softmax(-1).unsqueeze(-1) * v[:, :, :t+1]).sum(-2))
    return torch.stack(rows, dim=-2)


def test_two_rows_with_prefix(sol):
    keys = torch.zeros(1, 1, 5, 1)
    values = torch.arange(1., 6.).reshape_as(keys)
    past = (keys[:, :, :3], values[:, :, :3])
    out, _ = sol.cached_attention(keys[:, :, 3:], keys[:, :, 3:], values[:, :, 3:], past)
    torch.testing.assert_close(out, values.new_tensor([2.5, 3.]).view(1, 1, 2, 1))


def check_chunks(sol, sizes):
    q, k, v = inputs()
    want = full_attention(q, k, v)
    past = None
    start = 0
    for size in sizes:
        end = start + size
        chunk = slice(start, end)
        out, past = sol.cached_attention(q[:, :, chunk], k[:, :, chunk], v[:, :, chunk], past)
        torch.testing.assert_close(out, want[:, :, chunk])
        torch.testing.assert_close(past[0], k[:, :, :end])
        torch.testing.assert_close(past[1], v[:, :, :end])
        start = end


def test_prompt_and_single_token_decode(sol):
    check_chunks(sol, [4, 1, 1, 1])


def test_irregular_chunks(sol):
    check_chunks(sol, [1, 3, 1, 2])


def test_reuse_prefix_for_two_continuations(sol):
    q, k, v = inputs()
    prefix = slice(0, 3)
    _, past = sol.cached_attention(q[:, :, prefix], k[:, :, prefix], v[:, :, prefix])
    for index in (3, 6):
        new = slice(index, index + 1)
        out, _ = sol.cached_attention(q[:, :, new], k[:, :, new], v[:, :, new], past)
        indices = [0, 1, 2, index]
        want = full_attention(q[:, :, indices], k[:, :, indices], v[:, :, indices])
        torch.testing.assert_close(out, want[:, :, -1:])
        torch.testing.assert_close(past[0], k[:, :, prefix])
        torch.testing.assert_close(past[1], v[:, :, prefix])
