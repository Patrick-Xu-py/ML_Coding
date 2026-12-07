import math

import torch


def cached_attention(q, k_new, v_new, past=None):
    if past is None:
        keys, values = k_new, v_new
    else:
        keys = torch.cat((past[0], k_new), dim=-2)
        values = torch.cat((past[1], v_new), dim=-2)

    total = keys.size(-2)
    query_pos = torch.arange(total - q.size(-2), total, device=q.device)
    key_pos = torch.arange(total, device=q.device)
    future = key_pos > query_pos[:, None]
    scores = q @ keys.transpose(-2, -1) / math.sqrt(q.size(-1))
    weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    return weights @ values, (keys, values)
