import torch


def test_surrogate_value_and_gradient(sol):
    student = torch.tensor([[-2., -4.], [-1., -3.]], requires_grad=True)
    teacher = torch.tensor([[-1., -2.], [-2., -5.]], requires_grad=True)
    mask = torch.tensor([[True, False], [True, True]])
    loss = sol.opd_loss(student, teacher, mask)
    torch.testing.assert_close(loss, torch.tensor((2. - 1. - 6.) / 3))
    loss.backward()
    torch.testing.assert_close(student.grad, torch.tensor([[-1., 0.], [1., 2.]]) / 3)
    assert teacher.grad is None, "老师应该被冻结"


def test_matching_distributions(sol):
    student = torch.tensor([[-2., -0.3]], requires_grad=True)
    loss = sol.opd_loss(student, student.detach(), torch.ones_like(student).bool())
    torch.testing.assert_close(loss, torch.tensor(0.))
    loss.backward()
    torch.testing.assert_close(student.grad, torch.zeros_like(student))


def test_empty_mask(sol):
    student = torch.tensor([[-1.]], requires_grad=True)
    loss = sol.opd_loss(student, torch.tensor([[-2.]]), torch.tensor([[False]]))
    torch.testing.assert_close(loss, torch.tensor(0.))
    loss.backward()
    torch.testing.assert_close(student.grad, torch.zeros_like(student))


def test_expected_gradient_matches_exact_reverse_kl(sol):
    # Enumerate both possible draws at a single prefix and weight by sampling probability.
    logits = torch.tensor([0.4, -0.7], dtype=torch.float64, requires_grad=True)
    student = logits.log_softmax(dim=0)
    teacher = torch.tensor([0.25, 0.75], dtype=logits.dtype).log()
    mask = torch.tensor([[True]])
    expected_loss = sum(student[i].detach().exp() * sol.opd_loss(
        student[i].reshape(1, 1), teacher[i].reshape(1, 1), mask) for i in range(2))
    exact_kl = (student.exp() * (student - teacher)).sum()
    sampled_grad, = torch.autograd.grad(expected_loss, logits, retain_graph=True)
    exact_grad, = torch.autograd.grad(exact_kl, logits)
    torch.testing.assert_close(sampled_grad, exact_grad)
