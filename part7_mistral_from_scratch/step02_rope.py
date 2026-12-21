"""Step 2: RoPE. Run:  python -m part7_mistral_from_scratch.step02_rope"""

import math

import torch

from part7_mistral_from_scratch.config import tiny
from part7_mistral_from_scratch.rope import apply_rope, precompute_freqs


def at(vec, pos, cos, sin):
    return apply_rope(vec.view(1, 1, 1, -1), cos[pos:pos + 1], sin[pos:pos + 1]).view(-1)


def main():
    args = tiny()
    cos, sin = precompute_freqs(args.head_dim, args.context_len, args.rope_theta)

    print(f"1. One frequency per pair (head_dim={args.head_dim} -> {args.head_dim // 2} pairs):")
    freqs = torch.atan2(sin[1], cos[1])
    print("   radians per position:", [round(f, 4) for f in freqs.tolist()])
    print("   first pair turns fast, last pair barely moves.\n")

    print("2. The first pair of a vector [1, 0] at positions 0..4:")
    v = torch.zeros(args.head_dim)
    v[0] = 1.0
    for pos in range(5):
        a, b = at(v, pos, cos, sin)[:2].tolist()
        print(f"   pos {pos}: ({a:+.3f}, {b:+.3f})   angle {math.degrees(math.atan2(b, a)):6.1f} deg")
    print("   same point, turned 57.3 degrees (1 radian) further each step.\n")

    print("3. Attention score of the same query and key at different places:")
    torch.manual_seed(0)
    q, k = torch.randn(args.head_dim), torch.randn(args.head_dim)
    for m, n in [(5, 2), (40, 37), (100, 97), (5, 0), (5, 4)]:
        score = at(q, m, cos, sin) @ at(k, n, cos, sin)
        print(f"   query at {m:3d}, key at {n:3d} (distance {m - n}): score {score:+.4f}")
    print("   same distance -> same score, wherever the tokens sit.")


if __name__ == "__main__":
    main()
