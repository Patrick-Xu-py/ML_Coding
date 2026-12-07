import torch


def test_returns_loss_and_updates_weight(sol):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2.)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    loss = sol.regression_step(model, torch.tensor([[1.], [2.]]), torch.tensor([[0.], [1.]]), opt)
    assert isinstance(loss, float)
    assert abs(loss - 6.5) < 1e-6
    torch.testing.assert_close(model.weight, torch.tensor([[1.2]]))


def test_discards_gradients_from_previous_batch(sol):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.)
    model.weight.grad = torch.full_like(model.weight, 91.)
    opt = torch.optim.SGD(model.parameters(), lr=.25)
    sol.regression_step(model, torch.ones(1, 1), torch.zeros(1, 1), opt)
    torch.testing.assert_close(model.weight, torch.tensor([[.5]]))
