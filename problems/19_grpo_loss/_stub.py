import torch


def group_advantages(rewards, eps=1e-8):
    """Standardize rewards within each prompt. Shape (B, G)."""
    raise NotImplementedError


def grpo_loss(logp, old_logp, ref_logp, rewards, mask, clip_eps=0.2, beta=0.04):
    """Return the scalar GRPO loss from sampled-token log probabilities."""
    raise NotImplementedError
