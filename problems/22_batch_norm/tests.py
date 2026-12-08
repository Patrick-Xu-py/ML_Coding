import math

import torch


def test_hand_computed_training_statistics(sol):
    layer = sol.BatchNorm1d(1, eps=1., momentum=.5)
    a = 1 / math.sqrt(2)
    torch.testing.assert_close(layer(torch.tensor([[1.], [3.]])), torch.tensor([[-a], [a]]))
    torch.testing.assert_close(layer.running_mean, torch.tensor([1.]))
    torch.testing.assert_close(layer.running_var, torch.tensor([1.5]))


def test_two_batches_and_affine_gradients(sol):
    layer = sol.BatchNorm1d(3, eps=.02, momentum=.25).double()
    oracle = torch.nn.BatchNorm1d(3, eps=.02, momentum=.25).double()
    for module in (layer, oracle):
        with torch.no_grad():
            module.weight.copy_(torch.tensor([.5, -1., 2.]))
            module.bias.copy_(torch.tensor([1., 3., -2.]))
    g = torch.Generator().manual_seed(22)
    for shape in ((4, 3), (1, 3, 5)):
        x = torch.randn(shape, dtype=torch.float64, generator=g, requires_grad=True)
        upstream = torch.randn(shape, dtype=x.dtype, generator=g)
        out, want = layer(x), oracle(x)
        torch.testing.assert_close(out, want)
        got_grad = torch.autograd.grad(out, (x, layer.weight, layer.bias), upstream)
        ref_grad = torch.autograd.grad(want, (x, oracle.weight, oracle.bias), upstream)
        for got, expected in zip(got_grad, ref_grad):
            torch.testing.assert_close(got, expected)
        for name in ("running_mean", "running_var"):
            actual = dict(layer.named_buffers())[name]
            torch.testing.assert_close(actual, getattr(oracle, name))
            assert not actual.requires_grad, "The running buffers must stay outside the gradient graph."


def test_saved_statistics_drive_inference(sol):
    trained = sol.BatchNorm1d(2, eps=.25, momentum=.5)
    trained(torch.tensor([[1., -2.], [3., 4.]]))
    layer = sol.BatchNorm1d(2, eps=.25, momentum=.5).eval()
    layer.load_state_dict(trained.state_dict())
    before = {name: buf.clone() for name, buf in layer.named_buffers()}
    x = torch.tensor([[3., -1.]])
    expected = (x - trained.running_mean) / torch.sqrt(trained.running_var + .25)
    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(layer(torch.cat((x, 100 * x)))[:1], expected)
    torch.testing.assert_close(layer(x.unsqueeze(-1)), expected.unsqueeze(-1))
    for name, value in layer.named_buffers():
        torch.testing.assert_close(value, before[name])


def test_single_observation_rejected_before_update(sol):
    layer = sol.BatchNorm1d(2)
    for shape in ((1, 2), (1, 2, 1)):
        try:
            layer(torch.ones(shape))
        except ValueError:
            pass
        else:
            raise AssertionError("Raise ValueError for a single observation per channel in training.")
    torch.testing.assert_close(layer.running_mean, torch.zeros(2))
    torch.testing.assert_close(layer.running_var, torch.ones(2))
