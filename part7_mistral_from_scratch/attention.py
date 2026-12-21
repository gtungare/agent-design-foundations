"""Step 3: attention with grouped-query attention (GQA).

Each token makes three vectors from its hidden state:
  query  "what am I looking for?"
  key    "what do I contain?"
  value  "what do I pass on if you pick me?"
A token's output is a weighted average of the values of the tokens it may
see, weighted by how well its query matches their keys.

Mistral's change (paper, Section 2; GQA from Ainslie et al., 2023,
arXiv:2305.13245): 32 query heads share only 8 key/value heads. Each KV head
serves a group of 4 query heads, so the KV cache is 4x smaller and decoding
is faster, with quality close to full multi-head attention.

Layer names (wq, wk, wv, wo) match Mistral's reference code, so the real
weights load straight into this class in Step 9.
"""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from part7_mistral_from_scratch.cache import RollingKVCache
from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.mask import attention_mask
from part7_mistral_from_scratch.rope import apply_rope


def repeat_kv(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """(batch, seq, n_kv_heads, head_dim) -> (batch, seq, n_kv_heads * repeats, head_dim).

    Copies each KV head `repeats` times so it lines up with its group of
    query heads: query head h uses KV head h // repeats.
    """
    if repeats == 1:
        return x
    return torch.repeat_interleave(x, repeats, dim=2)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads
        self.head_dim = args.head_dim
        self.repeats = args.n_heads // args.n_kv_heads      # query heads per KV head (4 in Mistral)
        self.window = args.window_size
        self.scale = args.head_dim ** -0.5                   # 1 / sqrt(head_dim)

        # Projections. Keys and values are smaller: only n_kv_heads of them.
        self.wq = nn.Linear(args.dim, args.n_heads * args.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * args.head_dim, args.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                positions: torch.Tensor, cache: Optional[RollingKVCache] = None) -> torch.Tensor:
        """x: (batch, seq, dim) -> (batch, seq, dim). positions: (seq,) absolute positions."""
        batch, seq, _ = x.shape

        # 1. Project to queries, keys, values and split into heads.
        q = self.wq(x).view(batch, seq, self.n_heads, self.head_dim)
        k = self.wk(x).view(batch, seq, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(batch, seq, self.n_kv_heads, self.head_dim)

        # 2. Mark position on queries and keys (Step 2). Values are left alone.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 3. Add the cached past keys/values, if generating with a cache (Step 8).
        if cache is not None:
            k, v, k_pos = cache.update(k, v, positions)
        else:
            k_pos = positions

        # 4. GQA: copy each KV head so every query head has a partner.
        k = repeat_kv(k, self.repeats)
        v = repeat_kv(v, self.repeats)

        # 5. Heads first: (batch, heads, seq, head_dim).
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # 6. Scores: how well each query matches each key, scaled.
        scores = (q @ k.transpose(-2, -1)).float() * self.scale       # (batch, heads, seq, n_keys)

        # 7. Block the future and anything outside the window (Step 4).
        scores = scores + attention_mask(positions, k_pos, self.window)

        # 8. Scores -> weights that sum to 1, then a weighted average of values.
        weights = F.softmax(scores, dim=-1).type_as(q)
        out = weights @ v                                              # (batch, heads, seq, head_dim)

        # 9. Glue the heads back together and mix them with wo.
        out = out.transpose(1, 2).reshape(batch, seq, self.n_heads * self.head_dim)
        return self.wo(out)
