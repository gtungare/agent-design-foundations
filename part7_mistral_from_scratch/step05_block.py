"""Step 5: feed-forward + one transformer block. Run:  python -m part7_mistral_from_scratch.step05_block"""

import torch

from part7_mistral_from_scratch.block import TransformerBlock
from part7_mistral_from_scratch.config import mistral_7b, tiny
from part7_mistral_from_scratch.rope import freqs_for_positions


def count(module):
    return sum(p.numel() for p in module.parameters())


def main():
    torch.manual_seed(0)
    args = tiny()
    block = TransformerBlock(args).eval()
    pos = torch.arange(8)
    cos, sin = freqs_for_positions(pos, args.head_dim)
    x = torch.randn(1, 8, args.dim)
    with torch.no_grad():
        h = x + block.attention(block.attention_norm(x), cos, sin, pos)
        out = h + block.feed_forward(block.ffn_norm(h))
    print("1. One block on 8 tokens:")
    print(f"   input  {tuple(x.shape)}")
    print(f"   after attention + residual      {tuple(h.shape)}   changed by {(h - x).norm() / x.norm():.0%}")
    print(f"   after feed-forward + residual   {tuple(out.shape)}   changed by {(out - h).norm() / h.norm():.0%}")
    print("   each half adds an edit; the input is never thrown away.\n")

    with torch.device("meta"):
        real = TransformerBlock(mistral_7b())
    print("2. Where a real Mistral block's parameters are:")
    parts = {"attention (wq, wk, wv, wo)": real.attention, "feed-forward (w1, w2, w3)": real.feed_forward,
             "two RMSNorms": torch.nn.ModuleList([real.attention_norm, real.ffn_norm])}
    total = count(real)
    for name, m in parts.items():
        print(f"   {name:<28} {count(m):>12,}  ({count(m) / total:.1%})")
    print(f"   {'total per block':<28} {total:>12,}   x 32 blocks = {total * 32:,}")


if __name__ == "__main__":
    main()
