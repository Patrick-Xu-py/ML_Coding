import torch


def test_aligns_each_sequence(sol):
    ids = torch.tensor([[4, 9, 2], [7, 3, 8]])
    x, y = sol.next_token_pairs(ids)
    torch.testing.assert_close(x, torch.tensor([[4, 9], [7, 3]]))
    torch.testing.assert_close(y, torch.tensor([[9, 2], [3, 8]]))


def test_single_token_keeps_batch_axis(sol):
    ids = torch.tensor([[1], [2]])
    for part in sol.next_token_pairs(ids):
        torch.testing.assert_close(part, ids[:, :0])
