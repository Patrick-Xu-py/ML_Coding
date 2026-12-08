import math

import torch
import torch.nn.functional as F


def test_each_token_has_its_own_statistics(sol):
    layer = sol.LayerNorm(2, eps=1.)
    x = torch.tensor([[[1., 3.], [5., 5.]]])
    a = 1 / math.sqrt(2)
    want = torch.tensor([[[-a, a], [0., 0.]]])
    torch.testing.assert_close(layer(x), want)
    x[:, 1] = torch.tensor([900., -300.])
    torch.testing.assert_close(layer.eval()(x)[:, 0], want[:, 0])


def test_joint_axes_and_affine_parameters(sol):
    layer = sol.LayerNorm((2, 3)).double()
    params = dict(layer.named_parameters())
    torch.testing.assert_close(params["weight"], torch.ones(2, 3, dtype=torch.float64))
    torch.testing.assert_close(params["bias"], torch.zeros(2, 3, dtype=torch.float64))
    x = torch.arange(24, dtype=torch.float64).reshape(4, 3, 2).transpose(1, 2)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(1., 7.).reshape(2, 3))
        layer.bias.copy_(torch.tensor([[-1., 0., 1.], [3., 2., 1.]]))
    want = F.layer_norm(x, (2, 3), layer.weight, layer.bias)
    torch.testing.assert_close(layer(x), want)
    torch.testing.assert_close(layer.eval()(x), want)


def test_backward_matches_pytorch(sol):
    g = torch.Generator().manual_seed(21)
    x = torch.randn(2, 3, 4, generator=g, dtype=torch.float64, requires_grad=True)
    upstream = torch.randn(x.shape, generator=g, dtype=x.dtype)
    layer = sol.LayerNorm(4, eps=0.03).double()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([1., -2., 0.5, 3.]))
    inputs = (x, layer.weight, layer.bias)
    actual = torch.autograd.grad(layer(x), inputs, upstream)
    expected = torch.autograd.grad(F.layer_norm(x, (4,), layer.weight, layer.bias, 0.03), inputs, upstream)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


def test_singleton_group(sol):
    layer = sol.LayerNorm(1)
    with torch.no_grad():
        layer.bias.fill_(0.75)
    x = torch.tensor([[4.], [-2.]], requires_grad=True)
    out = layer(x)
    torch.testing.assert_close(out, torch.full_like(x, 0.75))
    torch.testing.assert_close(torch.autograd.grad(out.sum(), x)[0], torch.zeros_like(x))
