"""Step 9: load the real Mistral 7B weights into our own code.

Two published formats, both supported:

  v0.3  "reference" format (what @aiwith.ak's reel loads):
        params.json + consolidated.safetensors + tokenizer.model.v3
        Same layer names as our code, so the weights load as-is.
        No sliding window (v0.2+ removed it), 32K context, rope_theta 1e6.

  v0.1  Hugging Face format: the model the paper describes.
        config.json + model-*.safetensors + tokenizer.model
        sliding_window = 4096. Layer names differ, and the query/key
        weights are stored in a reordered layout (Hugging Face pairs the
        first and second half of each head for RoPE, we pair neighbours),
        so they are converted on load.

Needs ~15 GB of free RAM and disk. Both repos are gated on Hugging Face:
accept the terms on the model page, then `huggingface-cli login`.
"""

import json
from pathlib import Path
from typing import Dict, List

import torch

from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.model import Transformer

REPOS = {
    "v0.1": ("mistralai/Mistral-7B-v0.1", ["config.json", "model-*.safetensors", "tokenizer.model"]),
    "v0.3": ("mistralai/Mistral-7B-v0.3", ["params.json", "consolidated.safetensors", "tokenizer.model.v3"]),
}


def download(version: str, folder: Path) -> Path:
    from huggingface_hub import snapshot_download
    repo, patterns = REPOS[version]
    snapshot_download(repo_id=repo, allow_patterns=patterns, local_dir=str(folder))
    return folder


# ---------- reading the settings ----------

def args_from_params_json(p: dict) -> ModelArgs:
    """Reference format (v0.3)."""
    return ModelArgs(
        dim=p["dim"], n_layers=p["n_layers"], head_dim=p["head_dim"], hidden_dim=p["hidden_dim"],
        n_heads=p["n_heads"], n_kv_heads=p["n_kv_heads"],
        window_size=p.get("sliding_window"),          # absent in v0.3: no window
        context_len=p.get("max_seq_len", 32768), vocab_size=p["vocab_size"],
        norm_eps=p["norm_eps"], rope_theta=p.get("rope_theta", 10_000.0))


def args_from_hf_config(c: dict) -> ModelArgs:
    """Hugging Face format (v0.1)."""
    return ModelArgs(
        dim=c["hidden_size"], n_layers=c["num_hidden_layers"],
        head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
        hidden_dim=c["intermediate_size"], n_heads=c["num_attention_heads"],
        n_kv_heads=c["num_key_value_heads"], window_size=c.get("sliding_window"),
        context_len=c.get("max_position_embeddings", 8192), vocab_size=c["vocab_size"],
        norm_eps=c["rms_norm_eps"], rope_theta=c.get("rope_theta", 10_000.0))


# ---------- converting Hugging Face weights ----------

def unpermute_qk(w: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Undo Hugging Face's reordering of query/key weight rows.

    Within each head, HF stores the rows as [all first-halves, all second-halves];
    our RoPE (and Mistral's reference code) wants them interleaved in pairs.
    """
    out_dim, in_dim = w.shape
    half = out_dim // n_heads // 2
    return w.view(n_heads, 2, half, in_dim).transpose(1, 2).reshape(out_dim, in_dim)


def hf_to_reference(sd: Dict[str, torch.Tensor], args: ModelArgs) -> Dict[str, torch.Tensor]:
    """Rename HF keys to our names and fix the q/k layout."""
    out = {
        "tok_embeddings.weight": sd["model.embed_tokens.weight"],
        "norm.weight": sd["model.norm.weight"],
        "output.weight": sd["lm_head.weight"],
    }
    names = {"self_attn.q_proj": "attention.wq", "self_attn.k_proj": "attention.wk",
             "self_attn.v_proj": "attention.wv", "self_attn.o_proj": "attention.wo",
             "mlp.gate_proj": "feed_forward.w1", "mlp.down_proj": "feed_forward.w2",
             "mlp.up_proj": "feed_forward.w3", "input_layernorm": "attention_norm",
             "post_attention_layernorm": "ffn_norm"}
    for i in range(args.n_layers):
        for hf, ours in names.items():
            w = sd[f"model.layers.{i}.{hf}.weight"]
            if hf == "self_attn.q_proj":
                w = unpermute_qk(w, args.n_heads)
            elif hf == "self_attn.k_proj":
                w = unpermute_qk(w, args.n_kv_heads)
            out[f"layers.{i}.{ours}.weight"] = w
    return out


# ---------- building the model ----------

def _read_safetensors(files: List[Path]) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file
    sd: Dict[str, torch.Tensor] = {}
    for f in files:
        sd.update(load_file(str(f)))
    return sd


def build(args: ModelArgs, state_dict: Dict[str, torch.Tensor], dtype=torch.bfloat16) -> Transformer:
    # Create the model on the "meta" device: shapes only, no memory used.
    # assign=True then uses the loaded tensors directly, so 7B weights are
    # held in memory once, not twice.
    with torch.device("meta"):
        model = Transformer(args)
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model.to(dtype).eval()


def load_model(folder: Path, dtype=torch.bfloat16) -> Transformer:
    folder = Path(folder)
    if (folder / "params.json").exists():                          # v0.3 reference format
        args = args_from_params_json(json.loads((folder / "params.json").read_text()))
        sd = _read_safetensors([folder / "consolidated.safetensors"])
    else:                                                          # v0.1 Hugging Face format
        args = args_from_hf_config(json.loads((folder / "config.json").read_text()))
        sd = hf_to_reference(_read_safetensors(sorted(folder.glob("model-*.safetensors"))), args)
    return build(args, sd, dtype)


class Tokenizer:
    """Mistral's SentencePiece tokenizer (32,000 pieces in v0.1, 32,768 in v0.3)."""

    def __init__(self, folder: Path):
        import sentencepiece as spm
        folder = Path(folder)
        path = folder / "tokenizer.model.v3"
        if not path.exists():
            path = folder / "tokenizer.model"
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.bos_id, self.eos_id = self.sp.bos_id(), self.sp.eos_id()

    def encode(self, text: str, bos: bool = True) -> List[int]:
        return ([self.bos_id] if bos else []) + self.sp.encode(text)

    def decode(self, ids: List[int]) -> str:
        return self.sp.decode(ids)

    def pieces(self, text: str) -> List[str]:
        return self.sp.encode(text, out_type=str)
