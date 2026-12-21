"""Step 9 is tested on small synthetic checkpoints in both published formats.

Loading the real 7B weights needs a ~15 GB download, so it isn't part of the test run.
"""

import json

import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt
pytest.importorskip("safetensors")    # Step 9 extras: pip install -r part7_mistral_from_scratch/requirements-real.txt

from safetensors.torch import save_file

from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.load import load_model, unpermute_qk
from part7_mistral_from_scratch.model import Transformer
from part7_mistral_from_scratch.rope import apply_rope, freqs_for_positions

ARGS = ModelArgs(dim=32, n_layers=2, head_dim=8, hidden_dim=64, n_heads=4, n_kv_heads=2,
                 window_size=8, context_len=64, vocab_size=50, rope_theta=10_000.0)


def hf_permute(w, n_heads):
    """Hugging Face's conversion script (convert_llama_weights_to_hf.py), reproduced."""
    out_dim, in_dim = w.shape
    return w.view(n_heads, out_dim // n_heads // 2, 2, in_dim).transpose(1, 2).reshape(out_dim, in_dim)


def hf_rope(x, cos, sin):
    """Hugging Face's RoPE: pairs dimension i with i + head_dim/2 ("rotate_half")."""
    half = x.shape[-1] // 2
    cos = torch.cat([cos, cos], -1)[None, :, None, :]
    sin = torch.cat([sin, sin], -1)[None, :, None, :]
    rotated = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos + rotated * sin


def test_unpermute_undoes_hf_permute():
    w = torch.randn(32, 16)
    assert torch.equal(unpermute_qk(hf_permute(w, 4), 4), w)


def test_hf_layout_with_hf_rope_equals_our_layout_with_our_rope():
    # The reason for the conversion: attention scores must come out the same.
    torch.manual_seed(0)
    wq, wk = torch.randn(32, 32), torch.randn(32, 32)
    x = torch.randn(1, 6, 32)
    pos = torch.arange(6)
    cos, sin = freqs_for_positions(pos, 8)

    def scores(q, k):
        return torch.einsum("bshd,bthd->bhst", q, k)

    ours = scores(apply_rope((x @ wq.T).view(1, 6, 4, 8), cos, sin),
                  apply_rope((x @ wk.T).view(1, 6, 4, 8), cos, sin))
    hf = scores(hf_rope((x @ hf_permute(wq, 4).T).view(1, 6, 4, 8), cos, sin),
                hf_rope((x @ hf_permute(wk, 4).T).view(1, 6, 4, 8), cos, sin))
    assert torch.allclose(ours, hf, atol=1e-4)


def test_load_reference_format_v03(tmp_path):
    torch.manual_seed(0)
    model = Transformer(ARGS).eval()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp_path / "consolidated.safetensors"))
    (tmp_path / "params.json").write_text(json.dumps({
        "dim": 32, "n_layers": 2, "head_dim": 8, "hidden_dim": 64, "n_heads": 4, "n_kv_heads": 2,
        "sliding_window": 8, "norm_eps": 1e-5, "vocab_size": 50, "rope_theta": 10000.0}))
    loaded = load_model(tmp_path, dtype=torch.float32)
    ids = torch.randint(0, 50, (1, 12))
    with torch.no_grad():
        assert torch.allclose(model(ids), loaded(ids), atol=1e-6)


def test_load_hugging_face_format_v01(tmp_path):
    torch.manual_seed(0)
    model = Transformer(ARGS).eval()
    sd = model.state_dict()
    hf = {"model.embed_tokens.weight": sd["tok_embeddings.weight"], "model.norm.weight": sd["norm.weight"],
          "lm_head.weight": sd["output.weight"]}
    names = {"attention.wq": "self_attn.q_proj", "attention.wk": "self_attn.k_proj",
             "attention.wv": "self_attn.v_proj", "attention.wo": "self_attn.o_proj",
             "feed_forward.w1": "mlp.gate_proj", "feed_forward.w2": "mlp.down_proj",
             "feed_forward.w3": "mlp.up_proj", "attention_norm": "input_layernorm",
             "ffn_norm": "post_attention_layernorm"}
    for i in range(2):
        for ours, theirs in names.items():
            w = sd[f"layers.{i}.{ours}.weight"]
            if ours == "attention.wq":
                w = hf_permute(w, 4)
            if ours == "attention.wk":
                w = hf_permute(w, 2)
            hf[f"model.layers.{i}.{theirs}.weight"] = w
    save_file({k: v.contiguous() for k, v in hf.items()}, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({
        "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64, "num_attention_heads": 4,
        "num_key_value_heads": 2, "sliding_window": 8, "max_position_embeddings": 64,
        "vocab_size": 50, "rms_norm_eps": 1e-5, "rope_theta": 10000.0}))
    loaded = load_model(tmp_path, dtype=torch.float32)
    ids = torch.randint(0, 50, (1, 12))
    with torch.no_grad():
        assert torch.allclose(model(ids), loaded(ids), atol=1e-5)
