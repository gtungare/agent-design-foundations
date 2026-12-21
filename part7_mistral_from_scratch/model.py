"""Step 6: the full model, plus text generation.

    token IDs -> embedding -> n_layers blocks -> RMSNorm -> output head -> scores

The output is one score ("logit") per vocabulary entry for every position:
how likely each token is to come next. Module names match Mistral's
reference code (tok_embeddings, layers, norm, output) so real weights load
directly in Step 9.
"""

from typing import List, Optional

import torch
from torch import nn

from part7_mistral_from_scratch.block import TransformerBlock
from part7_mistral_from_scratch.cache import RollingKVCache
from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.rmsnorm import RMSNorm
from part7_mistral_from_scratch.rope import freqs_for_positions


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList([TransformerBlock(args) for _ in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)

    def forward(self, ids: torch.Tensor, start_pos: int = 0,
                cache: Optional[List[RollingKVCache]] = None) -> torch.Tensor:
        """ids: (batch, seq) -> logits: (batch, seq, vocab_size).

        start_pos: absolute position of ids[:, 0]. It is 0 for a whole text,
        and larger when feeding a later chunk or one new token with a cache.
        """
        seq = ids.shape[1]
        positions = torch.arange(start_pos, start_pos + seq, device=ids.device)
        cos, sin = freqs_for_positions(positions, self.args.head_dim, self.args.rope_theta)

        h = self.tok_embeddings(ids)
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, positions, cache[i] if cache is not None else None)
        return self.output(self.norm(h)).float()

    def make_cache(self, batch: int = 1, max_len: Optional[int] = None) -> List[RollingKVCache]:
        """One cache per layer. W slots with a window; max_len slots without one."""
        a = self.args
        rolling = a.window_size is not None
        size = a.window_size if rolling else (max_len or a.context_len)
        p = next(self.parameters())
        return [RollingKVCache(size, batch, a.n_kv_heads, a.head_dim, rolling, p.dtype, p.device)
                for _ in range(a.n_layers)]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def generate(model: Transformer, prompt: List[int], max_new: int, use_cache: bool = True,
             temperature: float = 0.0, chunk_size: Optional[int] = None, seed: int = 0,
             stop_id: Optional[int] = None) -> List[int]:
    """Generate max_new tokens after prompt. Returns only the new tokens.

    use_cache=True: pre-fill the cache with the prompt in chunks (paper,
    Section 2, "Pre-fill and Chunking"), then feed one token at a time.
    use_cache=False: re-run the whole text every step (slow, for comparison).
    temperature=0 picks the top-scoring token every time (greedy).
    """
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed)

    def pick(logits: torch.Tensor) -> int:
        if temperature == 0:
            return int(logits.argmax())
        probs = torch.softmax(logits / temperature, dim=-1).cpu()
        return int(torch.multinomial(probs, 1, generator=gen))

    tokens = list(prompt)
    new: List[int] = []
    if use_cache:
        cache = model.make_cache(1, max_len=len(prompt) + max_new)
        chunk = chunk_size or model.args.window_size or len(prompt)
        for start in range(0, len(prompt), chunk):        # pre-fill, chunk by chunk
            piece = torch.tensor([prompt[start:start + chunk]], device=device)
            logits = model(piece, start_pos=start, cache=cache)[0, -1]
        for _ in range(max_new):
            nxt = pick(logits)
            new.append(nxt)
            if nxt == stop_id:
                break
            logits = model(torch.tensor([[nxt]], device=device),
                           start_pos=len(tokens), cache=cache)[0, -1]
            tokens.append(nxt)
    else:
        for _ in range(max_new):
            logits = model(torch.tensor([tokens], device=device))[0, -1]
            nxt = pick(logits)
            new.append(nxt)
            tokens.append(nxt)
            if nxt == stop_id:
                break
    return new
