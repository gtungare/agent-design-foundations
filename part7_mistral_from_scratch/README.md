# Part 7: Mistral 7B from scratch

A step-by-step rebuild of the Mistral 7B architecture in plain PyTorch, with no model libraries.

Paper: Albert Q. Jiang et al., **"Mistral 7B"**, [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) (2023). Every design choice here points back to a section of it.

Inspired by @aiwith.ak's "Building an LLM from scratch" reel. That reel loads the v0.3 weights, where sliding-window attention is switched off. This part builds the paper's version, with sliding windows and the rolling buffer cache, and tests both.

## Setup

From the repo root, with your `.venv` active:

```bash
pip install -r part7_mistral_from_scratch/requirements.txt
pytest -q tests/test_part7_*.py
```

## Steps

Each step adds one building block, a test file that checks it, and a demo you can run.

| Step | What it builds | Paper | Run |
|---|---|---|---|
| 1 | Model config + RMSNorm | Table 1 | `python -m part7_mistral_from_scratch.step01_rmsnorm` |

## Two configs

- `mistral_7b()`: the real model, copied from the paper's Table 1.
- `tiny()`: the same design shrunk to train on a laptop CPU. It keeps 4 query heads per KV head, and a window shorter than the context so sliding windows matter.
