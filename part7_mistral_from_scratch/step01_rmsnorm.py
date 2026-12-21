"""Step 1: the config and RMSNorm. Run:  python -m part7_mistral_from_scratch.step01_rmsnorm"""

import torch

from part7_mistral_from_scratch.config import mistral_7b, tiny
from part7_mistral_from_scratch.rmsnorm import RMSNorm


def main():
    real, small = mistral_7b(), tiny()
    print("Mistral 7B config (paper, Table 1):")
    for k, v in vars(real).items():
        print(f"  {k:<12} {v:>10}   tiny: {getattr(small, k)}")

    print("\nRMSNorm on one token vector:")
    x = torch.tensor([[3.0, 4.0, -12.0, 0.5]])
    y = RMSNorm(4)(x)
    rms_in = x.pow(2).mean().sqrt().item()
    rms_out = y.pow(2).mean().sqrt().item()
    print(f"  input  {x.tolist()[0]}   rms = {rms_in:.3f}")
    print(f"  output {[round(v, 3) for v in y.tolist()[0]]}   rms = {rms_out:.3f}")
    print("  Same direction, size brought back to ~1.")


if __name__ == "__main__":
    main()
