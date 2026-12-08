import math

import torch
from torch import nn


def paired_layers(sol, width=12, heads=3):
    torch.manual_seed(25)
    layer = sol.MultiHeadAttention(width, heads).double()
    oracle = nn.MultiheadAttention(width, heads, bias=False, dropout=0., batch_first=True).double()
    with torch.no_grad():
        for proj, weight in zip((layer.q_proj, layer.k_proj, layer.v_proj),
                                oracle.in_proj_weight.chunk(3)):
            proj.weight.copy_(weight)
        layer.out_proj.weight.copy_(oracle.out_proj.weight)
    return layer, oracle


def test_constructor(sol):
    layer = sol.MultiHeadAttention(12, 3)
    expected = {name + ".weight" for name in ("q_proj", "k_proj", "v_proj", "out_proj")}
    params = dict(layer.named_parameters())
    assert set(params) == expected, "Register four independent bias-free projections."
    assert all(p.shape == (12, 12) and p.requires_grad for p in params.values())
    try:
        sol.MultiHeadAttention(10, 3)
    except ValueError:
        return
    raise AssertionError("Reject a head count that cannot divide the feature width.")


def test_hand_example(sol):
    layer = sol.MultiHeadAttention(2, 2).double()
    with torch.no_grad():
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.out_proj):
            proj.weight.copy_(torch.eye(2))
    q = torch.tensor([[[math.log(3), math.log(3)]]], dtype=torch.float64)
    k = q.new_tensor([[[1, -1], [0, 0]]])
    v = q.new_tensor([[[2, 4], [6, 8]]])
    out, weights = layer(q, k, v)
    torch.testing.assert_close(weights, q.new_tensor([[[[.75, .25]], [[.25, .75]]]]))
    torch.testing.assert_close(out, q.new_tensor([[[3., 7.]]]))
    masked, _ = layer(q, k, v, mask=torch.tensor([[False, True]]))
    torch.testing.assert_close(masked, v[:, 1:])


def test_self_attention_with_shared_causal_mask(sol):
    layer, oracle = paired_layers(sol)
    x = torch.randn(2, 5, 12, dtype=torch.float64)
    allowed = torch.ones(5, 5, dtype=torch.bool).tril()
    out, weights = layer(x, x, x, mask=allowed)
    want, probs = oracle(x, x, x, attn_mask=~allowed, average_attn_weights=False)
    torch.testing.assert_close(out, want)
    torch.testing.assert_close(weights, probs)
    assert torch.count_nonzero(weights[..., ~allowed]) == 0


def test_cross_attention_per_example_mask(sol):
    layer, oracle = paired_layers(sol)
    q, k, v = [torch.randn(2, 12, t, dtype=torch.float64).transpose(1, 2) for t in (4, 5, 5)]
    allowed = torch.ones(2, 4, 5, dtype=torch.bool)
    allowed[0, :, 0] = False
    allowed[1, ::2, 2:] = False
    out, weights = layer(q, k, v, mask=allowed)
    blocked = (~allowed).repeat_interleave(oracle.num_heads, dim=0)
    want, probs = oracle(q, k, v, attn_mask=blocked, average_attn_weights=False)
    torch.testing.assert_close(out, want)
    torch.testing.assert_close(weights, probs)


def test_single_head_backward(sol):
    layer, oracle = paired_layers(sol, width=4, heads=1)
    q, k, v = [torch.randn(2, t, 4, dtype=torch.float64, requires_grad=True) for t in (2, 3, 3)]
    out, weights = layer(q, k, v)
    want, probs = oracle(q, k, v, average_attn_weights=False)
    inputs = (q, k, v)
    projections = (layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight, layer.out_proj.weight)
    actual = torch.autograd.grad(out.square().sum() + weights.square().sum(), inputs + projections)
    expected = torch.autograd.grad(want.square().sum() + probs.square().sum(),
                                   inputs + (oracle.in_proj_weight, oracle.out_proj.weight))
    for got, ref in zip(actual, (*expected[:3], *expected[3].chunk(3), expected[4])):
        torch.testing.assert_close(got, ref)
