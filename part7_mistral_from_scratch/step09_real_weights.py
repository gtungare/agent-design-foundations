"""Step 9 (optional): run the real Mistral 7B in our code.

    pip install -r part7_mistral_from_scratch/requirements-real.txt
    huggingface-cli login            # after accepting the terms on the model page
    python -m part7_mistral_from_scratch.step09_real_weights --version v0.1 --download

Needs ~15 GB free disk and RAM. On a laptop CPU each token takes a few seconds.
v0.1 is the paper's model (sliding window 4,096). v0.3 is what the reel loads (no window).
"""

import argparse
import time
from pathlib import Path

import torch

from part7_mistral_from_scratch.load import Tokenizer, download, load_model
from part7_mistral_from_scratch.model import count_params, generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v0.1", "v0.3"], default="v0.1")
    ap.add_argument("--folder", type=Path, default=None, help="where the weights are (or go)")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--prompt", default="The three most important ideas in the Mistral 7B paper are")
    ap.add_argument("--tokens", type=int, default=30)
    a = ap.parse_args()
    folder = a.folder or Path("weights") / f"mistral-7b-{a.version}"

    if a.download:
        print(f"Downloading {a.version} into {folder} (about 15 GB)...")
        download(a.version, folder)

    tok = Tokenizer(folder)
    print("Tokenizer pieces:", tok.pieces(a.prompt))

    t = time.time()
    model = load_model(folder)
    print(f"Loaded {count_params(model):,} parameters in {time.time() - t:.0f}s, "
          f"window = {model.args.window_size}, rope_theta = {model.args.rope_theta:g}")

    ids = tok.encode(a.prompt)
    t = time.time()
    new = generate(model, ids, a.tokens, stop_id=tok.eos_id)
    print(f"\n{a.prompt}{tok.decode(new)}")
    print(f"\n({len(new)} tokens in {time.time() - t:.0f}s)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
