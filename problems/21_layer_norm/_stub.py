import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """Normalize the trailing dimensions, then apply weight and bias."""
        raise NotImplementedError
