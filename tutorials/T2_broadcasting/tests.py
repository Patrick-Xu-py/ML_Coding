import torch


def test_features_are_centered_independently(sol):
    x = torch.tensor([[[1., 10.], [3., 16.]], [[8., 4.], [2., 2.]]])
    original = x.clone()
    want = torch.tensor([[[-1., -3.], [1., 3.]], [[3., 1.], [-3., -1.]]])
    torch.testing.assert_close(sol.center_tokens(x), want)
    torch.testing.assert_close(x, original)


def test_one_token_centers_to_zero(sol):
    x = torch.arange(6, dtype=torch.float64).reshape(2, 1, 3)
    torch.testing.assert_close(sol.center_tokens(x), torch.zeros_like(x))
