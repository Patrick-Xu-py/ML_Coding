import torch
from torch import nn


class BatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        axes = (0,) if x.ndim == 2 else (0, 2)
        shape = (1, -1) if x.ndim == 2 else (1, -1, 1)
        if self.training:
            observations = x.numel() // x.size(1)
            if observations <= 1:
                raise ValueError("Training requires more than one observation per channel.")
            variance, mean = torch.var_mean(x, dim=axes, unbiased=False)
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                sample_variance = variance * (observations / (observations - 1))
                self.running_var.lerp_(sample_variance, self.momentum)
        else:
            mean, variance = self.running_mean, self.running_var
        normalized = (x - mean.reshape(shape)) * torch.rsqrt(variance.reshape(shape) + self.eps)
        return normalized * self.weight.reshape(shape) + self.bias.reshape(shape)
