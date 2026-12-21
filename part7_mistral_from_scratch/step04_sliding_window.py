"""Step 4: the sliding-window mask. Run:  python -m part7_mistral_from_scratch.step04_sliding_window"""

import torch

from part7_mistral_from_scratch.config import mistral_7b
from part7_mistral_from_scratch.mask import allowed, receptive_field


def show(ok):
    for i, row in enumerate(ok.int().tolist()):
        print(f"   tok {i:2d}  " + " ".join("#" if v else "." for v in row))


def main():
    n, w = 10, 3
    pos = torch.arange(n)
    print(f"1. Causal mask, {n} tokens (# = may attend, . = blocked):")
    show(allowed(pos, pos))
    print(f"\n2. Sliding window, W = {w}: each token sees itself and the {w - 1} before it:")
    show(allowed(pos, pos, window=w))
    print("   attention work per token is capped at W instead of growing with the text.\n")

    print("3. But information still travels further, one window per layer (paper, Figure 1):")
    n = 30
    for layers in (1, 2, 3, 4):
        reach = receptive_field(n, w, layers)[n - 1]
        oldest = int(reach.int().argmax())
        print(f"   after {layers} layer(s), token {n - 1} is influenced by tokens {oldest}..{n - 1}")
    r = mistral_7b()
    print(f"\n4. Real model: W = {r.window_size}, {r.n_layers} layers -> "
          f"about {r.n_layers} x {r.window_size} = {r.n_layers * r.window_size:,} tokens of reach "
          f"(the paper's 'approximately 131K').")


if __name__ == "__main__":
    main()
