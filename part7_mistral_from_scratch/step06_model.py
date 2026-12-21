"""Step 6: the full model. Run:  python -m part7_mistral_from_scratch.step06_model"""

import torch

from part7_mistral_from_scratch.config import mistral_7b, tiny
from part7_mistral_from_scratch.data import encode
from part7_mistral_from_scratch.model import Transformer, count_params


def main():
    torch.manual_seed(0)
    model = Transformer(tiny()).eval()
    ids = torch.tensor([encode("the cat sat")])
    with torch.no_grad():
        logits = model(ids)
    print(f"1. 'the cat sat' -> IDs {ids.tolist()[0]}")
    print(f"   logits shape {tuple(logits.shape)}: a score for each of 256 bytes, at each of 11 positions")
    top = torch.topk(torch.softmax(logits[0, -1], -1), 3)
    print("   untrained top guesses for the next byte:",
          ", ".join(f"ID {i} {p:.1%}" for p, i in zip(top.values.tolist(), top.indices.tolist())))
    print("   random bytes with tiny probabilities (1/256 = 0.4%): it knows nothing yet\n")

    with torch.device("meta"):
        real = Transformer(mistral_7b())
    print("2. Parameter counts:")
    print(f"   tiny model:  {count_params(model):>15,}")
    print(f"   Mistral 7B:  {count_params(real):>15,}   (built on the 'meta' device: shapes only, no memory)")
    emb = real.tok_embeddings.weight.numel()
    print(f"   of which embedding {emb:,} + output head {emb:,} + 32 blocks + final norm")


if __name__ == "__main__":
    main()
