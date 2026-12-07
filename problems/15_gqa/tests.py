import math

import torch


def inputs(hq, hkv):
    g = torch.Generator().manual_seed(15)
    return tuple(torch.randn(2, h, 5, 4, dtype=torch.float64, generator=g)
                 for h in (hq, hkv, hkv))


def oracle(q, k, v, causal):
    group = q.size(1) // k.size(1)
    heads = []
    for h in range(q.size(1)):
        tokens = []
        for t in range(q.size(2)):
            end = t + 1 if causal else k.size(2)
            keys = k[:, h // group, :end]
            scores = (q[:, h, t:t+1] * keys).sum(-1) / math.sqrt(q.size(-1))
            tokens.append((scores.softmax(-1).unsqueeze(-1) * v[:, h // group, :end]).sum(1))
        heads.append(torch.stack(tokens, dim=1))
    return torch.stack(heads, dim=1)


def test_consecutive_groups_and_causality(sol):
    q, k, v = inputs(6, 2)
    torch.testing.assert_close(sol.grouped_attention(q, k, v), oracle(q, k, v, True))


def test_multi_query_and_multi_head(sol):
    for hkv in (1, 4):
        q, k, v = inputs(4, hkv)
        torch.testing.assert_close(sol.grouped_attention(q, k, v, causal=False), oracle(q, k, v, False))


def test_shared_kv_gradients(sol):
    q, k, v = [x.requires_grad_() for x in inputs(4, 2)]
    def grads(out):
        return torch.autograd.grad(out.square().sum(), (q, k, v))
    got = grads(sol.grouped_attention(q, k, v, causal=False))
    want = grads(oracle(q, k, v, False))
    for actual, expected in zip(got, want):
        torch.testing.assert_close(actual, expected)
