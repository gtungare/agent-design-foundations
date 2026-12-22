# Part 7: Mistral 7B from scratch

A step-by-step rebuild of the Mistral 7B architecture in plain PyTorch, with no model libraries.

Paper: Albert Q. Jiang et al., **"Mistral 7B"**, [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) (2023). Every design choice here points back to a section of it.

Inspired by @aiwith.ak's "Building an LLM from scratch" reel. That reel loads the v0.3 weights, where sliding-window attention is switched off. This part builds the paper's version, with sliding windows and the rolling buffer cache, and tests both.

## Setup

From the repo root, with your `.venv` active:

```bash
pip install -r part7_mistral_from_scratch/requirements.txt
pytest -q tests -k part7                 # 55 tests, about 30 seconds (works on Windows too)
```

Step 9 (optional, real weights) needs extras: `pip install -r part7_mistral_from_scratch/requirements-real.txt`.

## The model

```
token IDs -> embedding -> 32 x [ RMSNorm -> attention -> add back -> RMSNorm -> feed-forward -> add back ]
          -> RMSNorm -> output head -> a score for every token in the vocabulary
```

Everything is the Llama recipe except attention, where the paper makes its changes: grouped-query attention, the sliding window, and the rolling buffer cache.

## Steps

Each step adds one building block, a test file that checks it, and a demo you can run with `python -m part7_mistral_from_scratch.<demo>`.

| Step | File | What it builds | Source | Demo |
|---|---|---|---|---|
| 1 | `config.py`, `rmsnorm.py` | Model settings + RMSNorm | Paper, Table 1; Zhang & Sennrich, 2019 | `step01_rmsnorm` |
| 2 | `rope.py` | Rotary position embeddings | Inherited from Llama (Su et al., 2021, arXiv:2104.09864) | `step02_rope` |
| 3 | `attention.py` | Attention with grouped-query attention (GQA) | Paper, Section 2; Ainslie et al., 2023, arXiv:2305.13245 | `step03_attention` |
| 4 | `mask.py` | Causal and sliding-window masks, receptive field | Paper, Section 2 and Figure 1 | `step04_sliding_window` |
| 5 | `feedforward.py`, `block.py` | SwiGLU feed-forward + one transformer block | Shazeer, 2020, arXiv:2002.05202 | `step05_block` |
| 6 | `model.py` | The full model and `generate` | Paper, Table 1 (7,241,732,096 parameters) | `step06_model` |
| 7 | `data.py`, `train.py` | Byte tokenizer, training text, training loop | Standard next-token training | `step07_train` (1-2 min) |
| 8 | `cache.py` | Rolling buffer KV cache + chunked pre-fill | Paper, Section 2 and Figures 2-3 | `step08_rolling_cache` |
| 9 | `load.py` | Load the real v0.1 or v0.3 weights + tokenizer | Paper; Hugging Face model cards | `step09_real_weights` (optional) |

## What the tests prove

- The config matches the paper's Table 1, and the full-size model has exactly 7,241,732,096 parameters (counted without allocating memory).
- RoPE makes attention scores depend only on the distance between tokens, and matches the complex-number version in Mistral's reference code.
- Tokens outside the window can't affect a token within one layer, and information reaches W-1 further back with every layer.
- **The rolling cache gives the same scores as full attention**, for any chunk sizes, while keeping only W slots.
- The tiny model's loss falls from 5.8 (blind guess) to about 0.2, and it writes grammatical sentences it never saw.
- Both weight formats (v0.3 reference, v0.1 Hugging Face) load into our code and give the same outputs as the original model. Tested on small synthetic checkpoints.

## Two configs

- `mistral_7b()`: the real model, copied from the paper's Table 1.
- `tiny()`: the same design shrunk to train on a laptop CPU (820K parameters). It keeps 4 query heads per KV head, and a window (32) shorter than the context (128) so the sliding window matters.

## One definition to know

Here a token with window W sees itself and the W-1 tokens before it, so the cache needs exactly W slots and pre-fill and cache always agree. Mistral's reference code lets a token see W+1 positions during pre-fill. The difference is one token out of 4,096.

## Step 9: the real model

```bash
pip install -r part7_mistral_from_scratch/requirements-real.txt
huggingface-cli login      # accept the terms on the model page first
python -m part7_mistral_from_scratch.step09_real_weights --version v0.1 --download
```

- `v0.1` is the model the paper describes (window 4,096), in Hugging Face format. The loader renames the layers and converts the query/key layout.
- `v0.3` is what the reel loads: no window, 32K context, `rope_theta` 1,000,000, in Mistral's own format.
- Needs about 15 GB of disk and RAM, and runs at a few seconds per token on a laptop CPU.

## Publish to Hugging Face

The `huggingface/` folder publishes the trained tiny model and a free in-browser demo:

| What | Where | Contents |
|---|---|---|
| Model repo | `huggingface.co/gtungare/mistral-from-scratch-tiny` | `model.safetensors`, `config.json`, model card |
| Space (demo) | `huggingface.co/spaces/gtungare/mistral-from-scratch` | A static page: the model runs in the visitor's browser in plain JavaScript (`space/model.js`, a port of the PyTorch code). It writes text with the rolling cache, then checks it against writing without the cache |

The Space is static on purpose: Gradio and Docker Spaces need a paid Hugging Face plan, static ones are free.
The JavaScript model matches PyTorch to within 0.00001 on every score.

```bash
pip install -r part7_mistral_from_scratch/requirements-real.txt
python -m part7_mistral_from_scratch.step07_train                     # if checkpoints/tiny.pt doesn't exist yet
hf auth login                                                          # token with WRITE access; never commit it
python -m part7_mistral_from_scratch.huggingface.publish --dry-run     # build hf_build/ only
python -m part7_mistral_from_scratch.huggingface.publish               # build and upload (--only space / --only model)
```

To try the page locally: `cd hf_build/space`, run `python -m http.server 8000`, and open http://localhost:8000.
