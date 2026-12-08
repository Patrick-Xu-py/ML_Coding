import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))
        self.eps = eps

    def forward(self, x):
        axes = tuple(range(-self.weight.ndim, 0))
        centered = x - x.mean(dim=axes, keepdim=True)
        variance = centered.square().mean(dim=axes, keepdim=True)
        return centered * torch.rsqrt(variance + self.eps) * self.weight + self.bias
