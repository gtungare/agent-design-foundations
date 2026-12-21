"""Step 7b: train the tiny model to predict the next byte.

The whole of LLM training in one loop:
  1. take a random slice of text,
  2. the input is the slice, the target is the same slice shifted by one,
  3. the loss is how surprised the model was by each real next token
     (cross-entropy),
  4. backpropagate and nudge every weight to be a little less surprised.

A model that knows nothing scores ln(256) = 5.55 (a uniform guess over 256 bytes).
"""

import math
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from part7_mistral_from_scratch.config import ModelArgs, tiny
from part7_mistral_from_scratch.data import encode, make_corpus
from part7_mistral_from_scratch.model import Transformer

CHECKPOINT = Path(__file__).parent / "checkpoints" / "tiny.pt"


def get_batch(data: torch.Tensor, batch: int, seq_len: int, gen: torch.Generator):
    """Random slices of the text: inputs, and the same slices shifted by one."""
    starts = torch.randint(0, len(data) - seq_len - 1, (batch,), generator=gen)
    x = torch.stack([data[s:s + seq_len] for s in starts])
    y = torch.stack([data[s + 1:s + seq_len + 1] for s in starts])
    return x, y


def train(args: Optional[ModelArgs] = None, steps: int = 600, batch: int = 16,
          lr: float = 3e-3, seed: int = 0, log_every: int = 50, verbose: bool = True
          ) -> Tuple[Transformer, List[float]]:
    args = args or tiny()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    data = torch.tensor(encode(make_corpus(seed=seed)), dtype=torch.long)
    model = Transformer(args)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        # Learning rate: short warm-up, then cosine decay to 10%.
        warm = min(1.0, step / 30)
        decay = 0.55 + 0.45 * math.cos(math.pi * step / steps)
        for g in opt.param_groups:
            g["lr"] = lr * warm * decay

        x, y = get_batch(data, batch, args.context_len, gen)
        logits = model(x)                                            # (batch, seq, 256)
        loss = F.cross_entropy(logits.view(-1, args.vocab_size), y.view(-1))

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # avoid sudden huge updates
        opt.step()

        losses.append(loss.item())
        if verbose and (step == 1 or step % log_every == 0):
            print(f"  step {step:4d}   loss {loss.item():.3f}   {time.time() - t0:5.1f}s")
    return model, losses


def save(model: Transformer, path: Path = CHECKPOINT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_or_train(path: Path = CHECKPOINT) -> Transformer:
    model = Transformer(tiny())
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        print("No checkpoint yet, training first (run step07_train to see it learn)...")
        model, _ = train(verbose=False)
        save(model, path)
    return model.eval()
