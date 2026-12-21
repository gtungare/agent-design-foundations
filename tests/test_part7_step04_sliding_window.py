import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.attention import Attention
from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.mask import allowed, attention_mask, receptive_field
from part7_mistral_from_scratch.rope import freqs_for_positions


def test_causal_mask_is_lower_triangle():
    pos = torch.arange(4)
    assert allowed(pos, pos).int().tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]


def test_window_keeps_only_last_w_tokens():
    pos = torch.arange(6)
    ok = allowed(pos, pos, window=3)
    assert ok[5].int().tolist() == [0, 0, 0, 1, 1, 1]       # token 5 sees 3, 4, 5
    assert ok.sum(dim=1).max() == 3                          # never more than W


def test_mask_values_are_zero_or_minus_inf():
    pos = torch.arange(3)
    m = attention_mask(pos, pos, window=2)
    assert m[2, 0] == float("-inf") and m[2, 1] == 0 and m[2, 2] == 0


def test_works_on_absolute_positions():
    # A chunk at positions 10..11 reading cached keys at 7..9.
    q, k = torch.tensor([10, 11]), torch.tensor([7, 8, 9, 10, 11])
    assert allowed(q, k, window=3).int().tolist() == [[0, 1, 1, 1, 0], [0, 0, 1, 1, 1]]


def test_tokens_outside_the_window_do_not_matter_in_one_layer():
    torch.manual_seed(0)
    args = ModelArgs(dim=32, n_layers=1, head_dim=8, hidden_dim=64, n_heads=4, n_kv_heads=2,
                     window_size=4, context_len=64, vocab_size=50)
    attn = Attention(args).eval()
    pos = torch.arange(12)
    cos, sin = freqs_for_positions(pos, 8)
    x = torch.randn(1, 12, 32)
    y = x.clone()
    y[:, :5] = torch.randn(1, 5, 32)              # change tokens 0..4, outside token 11's window
    with torch.no_grad():
        a, b = attn(x, cos, sin, pos), attn(y, cos, sin, pos)
    assert torch.allclose(a[:, 11], b[:, 11], atol=1e-6)


def test_receptive_field_grows_with_layers():
    # Paper, Figure 1: information moves up to W positions per layer.
    w, n = 4, 64
    for layers in (1, 2, 3):
        reach = receptive_field(n, w, layers)[n - 1]
        oldest = int(reach.int().argmax())
        assert n - 1 - oldest == layers * (w - 1)
