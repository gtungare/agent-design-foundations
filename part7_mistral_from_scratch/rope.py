"""RoPE: rotary position embeddings.

Attention on its own can't tell word order: "dog bites man" and "man bites
dog" contain the same tokens. RoPE (Su et al., 2021, arXiv:2104.09864) marks
position by *rotating* each query and key vector by an angle that grows with
the token's position. Mistral uses it in every attention layer, like Llama.

How:
  1. Split a head's vector into pairs of neighbours: (x0,x1), (x2,x3), ...
  2. Treat each pair as a point on a 2-D plane.
  3. Rotate pair i at position m by the angle  m * freq_i,
     where freq_i = 1 / theta^(2i / head_dim).
     Early pairs spin fast, later pairs spin slowly, like clock hands.

Why it works: the dot product of two rotated vectors depends only on the
*difference* of their angles. So the attention score between a query at
position m and a key at position n depends on m - n, their distance, and
not on where in the text they sit.
"""

import torch


def freqs_for_positions(positions: torch.Tensor, head_dim: int, theta: float = 10_000.0):
    """cos and sin of the rotation angles for the given token positions.

    positions: 1-D tensor of absolute positions, e.g. tensor([0, 1, 2]).
    Returns two tensors of shape (len(positions), head_dim // 2):
    row r holds the cos / sin of positions[r]'s angle for every pair.
    """
    # One frequency per pair: 1, then smaller and smaller.
    pair_index = torch.arange(0, head_dim, 2, device=positions.device).float()  # 0, 2, ..., head_dim-2
    freqs = 1.0 / (theta ** (pair_index / head_dim))                            # (head_dim // 2,)

    angles = torch.outer(positions.float(), freqs)          # (len(positions), head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def precompute_freqs(head_dim: int, max_pos: int, theta: float = 10_000.0):
    """cos and sin for every position 0 .. max_pos-1, computed once."""
    return freqs_for_positions(torch.arange(max_pos), head_dim, theta)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate every pair of numbers in x by its position's angle.

    x:        (batch, seq_len, n_heads, head_dim)   queries or keys
    cos, sin: (seq_len, head_dim // 2)               rows for these tokens' positions
    """
    # Group neighbours into pairs: (..., head_dim) -> (..., head_dim // 2, 2)
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    a, b = pairs[..., 0], pairs[..., 1]                     # first and second of each pair

    # Line cos/sin up with x: add a batch axis in front and a heads axis.
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]

    # The 2-D rotation formula, applied to every pair at once.
    a_rot = a * cos - b * sin
    b_rot = a * sin + b * cos

    # Put the pairs back side by side and restore the original shape and type.
    return torch.stack([a_rot, b_rot], dim=-1).flatten(-2).type_as(x)
