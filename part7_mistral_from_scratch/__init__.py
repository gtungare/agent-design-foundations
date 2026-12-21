"""Part 7: Mistral 7B rebuilt from scratch, one piece at a time.

Paper: Jiang et al., "Mistral 7B", arXiv:2310.06825 (2023).

Files in build order:
  config.py       settings (Table 1)                   step01
  rmsnorm.py      RMSNorm                              step01
  rope.py         rotary position embeddings           step02
  attention.py    attention + grouped-query attention  step03
  mask.py         causal + sliding-window masks        step04
  feedforward.py  SwiGLU feed-forward                  step05
  block.py        one transformer block                step05
  model.py        the full model + generate            step06
  data.py         byte tokenizer + training text       step07
  train.py        the training loop                    step07
  cache.py        rolling buffer KV cache              step08
  load.py         real Mistral weights + tokenizer     step09
"""
