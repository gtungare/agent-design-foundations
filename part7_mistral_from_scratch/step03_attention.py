"""Step 3: attention with GQA. Run:  python -m part7_mistral_from_scratch.step03_attention"""

import torch

from part7_mistral_from_scratch.attention import Attention
from part7_mistral_from_scratch.config import mistral_7b, tiny
from part7_mistral_from_scratch.rope import freqs_for_positions


def main():
    torch.manual_seed(0)
    args = tiny()
    attn = Attention(args).eval()
    print(f"1. Tiny model: {args.n_heads} query heads share {args.n_kv_heads} KV heads "
          f"({attn.repeats} query heads per KV head).")
    print(f"   wq {tuple(attn.wq.weight.shape)}  wk {tuple(attn.wk.weight.shape)}  "
          f"wv {tuple(attn.wv.weight.shape)}  wo {tuple(attn.wo.weight.shape)}\n")

    seq = 6
    pos = torch.arange(seq)
    cos, sin = freqs_for_positions(pos, args.head_dim)
    x = torch.randn(1, seq, args.dim)
    with torch.no_grad():
        out = attn(x, cos, sin, pos)
    print(f"2. Shapes: in {tuple(x.shape)} -> out {tuple(out.shape)} (same shape, new content)\n")

    # Look inside: the attention weights of head 0 (untrained, so they are spread out).
    with torch.no_grad():
        q = attn.wq(x).view(1, seq, args.n_heads, args.head_dim)
        k = attn.wk(x).view(1, seq, args.n_kv_heads, args.head_dim)
        from part7_mistral_from_scratch.rope import apply_rope
        q, k = apply_rope(q, cos, sin)[0, :, 0], apply_rope(k, cos, sin)[0, :, 0]
        scores = (q @ k.T) * attn.scale
        scores = scores.masked_fill(torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1), float("-inf"))
        w = torch.softmax(scores, dim=-1)
    print("3. Head 0 attention weights (row = query token, column = key token):")
    for i in range(seq):
        print("   tok", i, " ".join(f"{v:.2f}" if v > 0 else "  . " for v in w[i].tolist()))
    print("   each row sums to 1; the dots above the diagonal are the future, blocked.\n")

    real = mistral_7b()
    per_token = 2 * real.n_layers * real.head_dim * 2               # K and V, bytes in fp16
    print("4. Why GQA matters for the real model (KV cache, 16-bit numbers):")
    for heads, name in [(real.n_heads, "without GQA (32 KV heads)"), (real.n_kv_heads, "with GQA (8 KV heads)   ")]:
        mb = per_token * heads / 1024 ** 2
        print(f"   {name}: {mb:.3f} MB per token, {mb * 8192 / 1024:.1f} GB for 8,192 tokens")


if __name__ == "__main__":
    main()
