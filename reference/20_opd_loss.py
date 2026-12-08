import torch


def opd_loss(student_logp, teacher_logp, mask):
    student = student_logp[mask]
    advantage = (teacher_logp[mask] - student).detach()
    return -(advantage * student).sum() / max(student.numel(), 1)
