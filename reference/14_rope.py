import torch


def apply_rope(x, positions, base=10000.0):
    dim = x.size(-1)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    channels = torch.arange(0, dim, 2, device=x.device, dtype=dtype)
    inv_freq = base ** (-channels / dim)
    angles = positions.reshape(-1, 1, x.size(-2), 1).to(dtype) * inv_freq
    c, s = angles.cos(), angles.sin()
    even, odd = x[..., ::2], x[..., 1::2]
    rotated = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
    return rotated.flatten(-2).to(x.dtype)
