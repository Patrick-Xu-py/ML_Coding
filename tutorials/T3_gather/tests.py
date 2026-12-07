import torch


def test_distinct_choices_at_each_token(sol):
    scores = torch.arange(24.).reshape(2, 3, 4)
    ids = torch.tensor([[3, 0, 2], [1, 3, 0]])
    want = torch.tensor([[3., 4., 10.], [13., 19., 20.]])
    torch.testing.assert_close(sol.token_scores(scores, ids), want)


def test_single_example_single_position(sol):
    torch.testing.assert_close(sol.token_scores(torch.tensor([[[2., 5.]]]), torch.tensor([[1]])), torch.tensor([[5.]]))
