import torch


def opd_loss(student_logp, teacher_logp, mask):
    """Return a scalar on-policy distillation surrogate on sampled tokens."""
    raise NotImplementedError
