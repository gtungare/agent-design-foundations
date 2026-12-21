"""Step 5b: one transformer block.

    h   = x + attention( RMSNorm(x) )      tokens share information
    out = h + feed_forward( RMSNorm(h) )   each token thinks on its own

The "x +" and "h +" are residual connections: each half adds a small edit
to the token's vector instead of replacing it, which is what lets 32 blocks
stack without the signal getting lost. Mistral 7B stacks 32 of these.
"""

from typing import Optional

import torch
from torch import nn

from part7_mistral_from_scratch.attention import Attention
from part7_mistral_from_scratch.cache import RollingKVCache
from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.feedforward import FeedForward
from part7_mistral_from_scratch.rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.attention = Attention(args)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.feed_forward = FeedForward(args)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                positions: torch.Tensor, cache: Optional[RollingKVCache] = None) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x), cos, sin, positions, cache)
        return h + self.feed_forward(self.ffn_norm(h))
