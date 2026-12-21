"""RMSNorm: keeps each token's vector at a steady size.

Mistral, like Llama, normalizes before attention and before the feed-forward
layer. RMSNorm (Zhang & Sennrich, 2019, arXiv:1910.07467) is a cheaper
LayerNorm: it skips subtracting the mean and only divides by the
root-mean-square, then multiplies by a learned per-feature scale.

    rms(x) = sqrt(mean(x_i^2) + eps)
    y_i    = x_i / rms(x) * weight_i
"""

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # One learned scale per feature. Starts at 1, so at first it changes nothing.
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim). Do the math in float32 for stability, then cast back,
        # the same way Mistral's reference code does.
        x32 = x.float()
        rms = torch.sqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 / rms).type_as(x) * self.weight
