---
title: Mistral 7B From Scratch
emoji: 🌬️
colorFrom: indigo
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Mistral 7B rebuilt tiny, running in your browser
models:
  - gtungare/mistral-from-scratch-tiny
---

# Mistral 7B from scratch, running in your browser

A tiny model with Mistral 7B's architecture (grouped-query attention, sliding-window attention,
rolling buffer cache), rebuilt from scratch. The model runs entirely in the browser in plain
JavaScript (`model.js`, a line-by-line port of the PyTorch code). The page writes text with the
rolling cache, then checks it against writing without the cache.

Paper: Jiang et al., "Mistral 7B", arXiv:2310.06825 (2023).
Code: https://github.com/gtungare/agent-design-foundations/tree/main/part7_mistral_from_scratch
