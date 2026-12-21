"""Step 4: the attention mask, causal and sliding-window.

The mask says which keys each query may look at. It is built from the
*absolute positions* of the tokens, so the same function works for a full
sequence, for one chunk of a long prompt, and for a single new token reading
from the cache.

Two rules (Mistral 7B paper, Section 2, "Sliding Window Attention"):
  causal:          a token never looks at the future       (key_pos <= query_pos)
  sliding window:  a token only looks back W positions     (query_pos - key_pos < W)

With the window, each token sees itself and the W-1 tokens before it: W
tokens at most, so the cache never needs more than W entries (Step 8).
Mistral's reference code lets a token see W+1 positions during prefill;
here prefill and the rolling cache use the same W, so they agree exactly.
"""

from typing import Optional

import torch


def allowed(q_pos: torch.Tensor, k_pos: torch.Tensor, window: Optional[int] = None) -> torch.Tensor:
    """(len_q, len_k) True where query i may attend to key j."""
    back = q_pos[:, None] - k_pos[None, :]      # how many positions back the key is
    ok = back >= 0                              # causal: no peeking ahead
    if window is not None:
        ok = ok & (back < window)               # sliding window: not too far back
    return ok


def attention_mask(q_pos: torch.Tensor, k_pos: torch.Tensor, window: Optional[int] = None) -> torch.Tensor:
    """Additive mask: 0 where allowed, -inf where blocked.

    Added to the attention scores before softmax, -inf becomes a weight of 0.
    """
    mask = torch.zeros(len(q_pos), len(k_pos), device=q_pos.device)
    return mask.masked_fill(~allowed(q_pos, k_pos, window), float("-inf"))


def receptive_field(seq_len: int, window: int, n_layers: int) -> torch.Tensor:
    """Which input positions can influence each token after n_layers.

    One layer lets information move back up to W-1 positions; stacking
    layers compounds it. This is the paper's Figure 1 argument: after k
    layers, information can travel about k * W tokens.
    """
    pos = torch.arange(seq_len)
    step = allowed(pos, pos, window).int()
    reach = torch.eye(seq_len, dtype=torch.int)
    for _ in range(n_layers):
        reach = ((step @ reach) > 0).int()
    return reach.bool()
