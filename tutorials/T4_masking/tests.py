import torch


def test_forbidden_large_scores_receive_zero(sol):
    scores = torch.tensor([[[[-3., 90., -3.], [42., 3., 100.]]]])
    allowed = torch.tensor([[True, False, True], [False, True, False]])
    torch.testing.assert_close(sol.attention_probs(scores, allowed), torch.tensor([[[[.5, 0., .5], [0., 1., 0.]]]]))


def test_broadcasts_over_examples_and_heads(sol):
    scores = torch.arange(48, dtype=torch.float64).reshape(2, 3, 2, 4) / 5
    allowed = torch.tensor([[True, False, True, True], [False, True, True, False]])
    want = torch.zeros_like(scores)
    for t in range(2):
        want[:, :, t, allowed[t]] = scores[:, :, t, allowed[t]].softmax(-1)
    torch.testing.assert_close(sol.attention_probs(scores, allowed), want)
