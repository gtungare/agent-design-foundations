"""Step 5a: the feed-forward layer (SwiGLU).

After attention lets tokens share information, each token is processed on
its own by this small network. It widens the vector (dim -> hidden_dim),
applies a gated non-linearity, and shrinks it back.

SwiGLU (Shazeer, 2020, arXiv:2002.05202), as in Llama and Mistral:
    out = w2( silu(w1 x) * (w3 x) )
w1 x decides how much of each feature to let through (the gate),
w3 x is the content being let through, w2 brings it back to dim.
"""

import torch
import torch.nn.functional as F
from torch import nn

from part7_mistral_from_scratch.config import ModelArgs


class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.w1 = nn.Linear(args.dim, args.hidden_dim, bias=False)   # gate
        self.w2 = nn.Linear(args.hidden_dim, args.dim, bias=False)   # back down
        self.w3 = nn.Linear(args.dim, args.hidden_dim, bias=False)   # content

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
