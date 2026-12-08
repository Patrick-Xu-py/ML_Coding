import math

import torch


def test_group_normalization(sol):
    rewards = torch.tensor([[1., 3.], [9., 9.], [30., 10.]])
    expected = torch.tensor([[-1., 1.], [0., 0.], [1., -1.]])
    torch.testing.assert_close(sol.group_advantages(rewards), expected)
    torch.testing.assert_close(sol.group_advantages(rewards[:, :1]), torch.zeros(3, 1))
    torch.testing.assert_close(sol.group_advantages(rewards[:1], eps=1), expected[:1] / 2)


def test_clipping_both_signs_and_response_lengths(sol):
    ratio = torch.tensor([[[1.5, 0.5, 1.0], [1.5, 0.5, 0.9]]])
    old = torch.full_like(ratio, -2.)
    current = (old + ratio.log()).requires_grad_()
    mask = torch.tensor([[[True, True, False], [True, True, True]]])
    rewards = torch.tensor([[0., 2.]])
    loss = sol.grpo_loss(current, old, current.detach(), rewards, mask, beta=0.)
    # Negative advantage uses the larger ratio. Positive uses the smaller.
    expected = ((1.5 + 0.8) / 2 - (1.2 + 0.5 + 0.9) / 3) / 2
    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[[1.5 / 4, 0., 0.],
                                                           [0., -0.5 / 6, -0.9 / 6]]]))


def test_reference_penalty_and_frozen_inputs(sol):
    current = torch.tensor([[[-2.], [-2.]]], requires_grad=True)
    old = current.detach().clone().requires_grad_()
    reference = (current.detach() + math.log(2)).requires_grad_()
    rewards = torch.tensor([[1., 1.]], requires_grad=True)
    loss = sol.grpo_loss(current, old, reference, rewards, torch.ones_like(old).bool(), beta=0.3)
    torch.testing.assert_close(loss, torch.tensor(0.3 * (1 - math.log(2))))
    loss.backward()
    torch.testing.assert_close(current.grad, torch.full_like(current, -0.15))
    assert all(x.grad is None for x in (old, reference, rewards)), "固定输入不应接收梯度"
