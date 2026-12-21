"""Step 8: the rolling buffer KV cache.

When generating, each new token needs the keys and values of earlier tokens.
Recomputing them every step is wasteful, so they are kept in a cache.

With a sliding window, no token ever looks back W or more positions, so the
cache only needs W slots. Position i is stored in slot i % W: once i passes
W, the oldest entry is overwritten (Mistral 7B paper, Section 2, "Rolling
Buffer Cache", Figure 2). Memory stays fixed however long the text gets.

Without a window (Mistral v0.2/v0.3), the same class is used with one slot
per position and no wrapping: a plain KV cache.
"""

import torch


class RollingKVCache:
    def __init__(self, size: int, batch: int, n_kv_heads: int, head_dim: int,
                 rolling: bool = True, dtype=torch.float32, device="cpu"):
        self.size = size              # number of slots: W, or the max length if not rolling
        self.rolling = rolling
        self.k = torch.zeros(batch, size, n_kv_heads, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        # Which absolute position each slot holds; -1 means empty.
        self.pos = torch.full((size,), -1, dtype=torch.long, device=device)

    def update(self, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor):
        """Return past + new keys/values in time order, then store the new ones.

        k, v:      (batch, n_new, n_kv_heads, head_dim) for the new tokens
        positions: (n_new,) their absolute positions
        Returns k_all, v_all, k_positions for attention to use.
        """
        n_new = k.shape[1]
        assert n_new <= self.size, "a chunk can't be longer than the cache"
        if not self.rolling:
            assert int(positions.max()) < self.size, "cache is full: make it bigger"

        # 1. What is already cached, sorted oldest to newest.
        filled = (self.pos >= 0).nonzero().squeeze(1)
        order = filled[torch.argsort(self.pos[filled])]
        k_all = torch.cat([self.k[:, order], k], dim=1)
        v_all = torch.cat([self.v[:, order], v], dim=1)
        k_pos = torch.cat([self.pos[order], positions])

        # 2. Write the new tokens into their slots, overwriting the oldest.
        slots = positions % self.size
        self.k[:, slots] = k.detach().to(self.k.dtype)
        self.v[:, slots] = v.detach().to(self.v.dtype)
        self.pos[slots] = positions
        return k_all, v_all, k_pos

    def memory_slots(self) -> int:
        return self.size
