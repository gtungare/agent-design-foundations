"""Model hyperparameters.

Every number for the real model comes from Table 1 of the Mistral 7B paper:
Jiang et al., "Mistral 7B", arXiv:2310.06825 (2023).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelArgs:
    dim: int            # width of each token's vector (the "hidden size")
    n_layers: int       # how many transformer blocks are stacked
    head_dim: int       # width of one attention head
    hidden_dim: int     # inner width of the feed-forward layer
    n_heads: int        # query heads per layer
    n_kv_heads: int     # key/value heads per layer (fewer than n_heads = GQA)
    window_size: Optional[int]  # sliding-window size W: a token sees itself + W-1 before it. None = no window
    context_len: int    # longest sequence the model was trained on
    vocab_size: int     # how many distinct token IDs exist
    norm_eps: float = 1e-5        # small number that keeps RMSNorm from dividing by 0
    rope_theta: float = 10_000.0  # base of the RoPE rotation frequencies

    def __post_init__(self):
        # Query heads are split evenly into groups, one group per KV head.
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be a multiple of n_kv_heads"
        assert self.head_dim % 2 == 0, "RoPE rotates pairs of numbers, so head_dim must be even"
        assert self.window_size is None or self.window_size >= 1, "window_size must be at least 1"


def mistral_7b() -> ModelArgs:
    """The real Mistral 7B (v0.1), exactly as listed in the paper's Table 1."""
    return ModelArgs(
        dim=4096,
        n_layers=32,
        head_dim=128,
        hidden_dim=14336,
        n_heads=32,
        n_kv_heads=8,
        window_size=4096,
        context_len=8192,
        vocab_size=32000,
    )


def tiny() -> ModelArgs:
    """Same shape of model, shrunk so it trains on a laptop CPU in minutes.

    Ratios are kept from the real model: 4 query heads per KV head, and
    the window is smaller than the context so sliding windows actually matter.
    """
    return ModelArgs(
        dim=128,
        n_layers=4,
        head_dim=16,
        hidden_dim=384,
        n_heads=8,
        n_kv_heads=2,
        window_size=32,
        context_len=128,
        vocab_size=256,   # one token per byte, so we need no tokenizer download
    )
