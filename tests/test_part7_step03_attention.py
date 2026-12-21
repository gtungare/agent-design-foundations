import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.attention import Attention, repeat_kv
from part7_mistral_from_scratch.config import ModelArgs, mistral_7b
from part7_mistral_from_scratch.rope import freqs_for_positions


def small(window=None, n_kv_heads=2):
    return ModelArgs(dim=32, n_layers=1, head_dim=8, hidden_dim=64, n_heads=4,
                     n_kv_heads=n_kv_heads, window_size=window, context_len=64, vocab_size=50)


def run(attn, x):
    pos = torch.arange(x.shape[1])
    cos, sin = freqs_for_positions(pos, attn.head_dim)
    return attn(x, cos, sin, pos)


def test_output_shape_matches_input():
    torch.manual_seed(0)
    x = torch.randn(2, 10, 32)
    assert run(Attention(small()), x).shape == (2, 10, 32)


def test_repeat_kv_groups_heads():
    # 2 KV heads, 4 query heads: query heads 0,1 use KV head 0; 2,3 use KV head 1.
    kv = torch.stack([torch.zeros(3), torch.ones(3)]).view(1, 1, 2, 3)
    out = repeat_kv(kv, 2)
    assert out.shape == (1, 1, 4, 3)
    assert out[0, 0, :, 0].tolist() == [0, 0, 1, 1]


def test_gqa_makes_kv_projections_smaller():
    a = Attention(small(n_kv_heads=2))
    assert a.wq.weight.shape == (32, 32)
    assert a.wk.weight.shape == (16, 32)          # half the size: 2 KV heads instead of 4


def test_real_mistral_kv_is_4x_smaller_than_queries():
    with torch.device("meta"):
        a = Attention(mistral_7b())
    assert a.wq.weight.shape == (4096, 4096)
    assert a.wk.weight.shape == (1024, 4096)      # 8 KV heads x 128
    assert a.repeats == 4


def test_causal_future_tokens_do_not_change_the_past():
    torch.manual_seed(0)
    attn = Attention(small()).eval()
    x = torch.randn(1, 8, 32)
    y = x.clone()
    y[:, 5:] = torch.randn(1, 3, 32)              # change only tokens 5, 6, 7
    with torch.no_grad():
        a, b = run(attn, x), run(attn, y)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)
    assert not torch.allclose(a[:, 5:], b[:, 5:])


def test_one_kv_head_per_query_head_is_plain_multi_head():
    torch.manual_seed(0)
    a = Attention(small(n_kv_heads=4))
    assert a.repeats == 1 and a.wk.weight.shape == a.wq.weight.shape
