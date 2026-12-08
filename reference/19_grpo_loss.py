import torch


def group_advantages(rewards, eps=1e-8):
    rewards = rewards.detach()
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    scale = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return centered / (scale + eps)


def grpo_loss(logp, old_logp, ref_logp, rewards, mask, clip_eps=0.2, beta=0.04):
    advantage = group_advantages(rewards).unsqueeze(-1)
    log_ratio = (logp - old_logp.detach()).masked_fill(~mask, 0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    objective = torch.minimum(ratio * advantage, clipped * advantage)

    delta = (ref_logp.detach() - logp).masked_fill(~mask, 0)
    penalty = delta.expm1() - delta
    token_loss = (-objective + beta * penalty).masked_fill(~mask, 0)
    return (token_loss.sum(dim=-1) / mask.sum(dim=-1)).mean()
