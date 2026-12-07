import torch


def test_each_head_uses_its_own_channels(sol):
    q = torch.tensor([[[1., 2., 3., 4.]]])
    k = torch.tensor([[[2., 1., 1., 0.], [0., 3., 0., 2.]]])
    torch.testing.assert_close(sol.head_scores(q, k, 2), torch.tensor([[[[4., 6.]], [[3., 8.]]]]))


def test_different_query_and_key_lengths(sol):
    q = torch.arange(36.).reshape(2, 3, 6)
    k = torch.arange(48.).reshape(2, 4, 6)
    want = torch.stack([q[:, :, i:i+2] @ k[:, :, i:i+2].transpose(1, 2) for i in (0, 2, 4)], dim=1)
    torch.testing.assert_close(sol.head_scores(q, k, 3), want)
