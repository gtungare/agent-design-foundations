import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.config import mistral_7b, tiny
from part7_mistral_from_scratch.rmsnorm import RMSNorm


def test_real_config_matches_paper_table_1():
    a = mistral_7b()
    assert (a.dim, a.n_layers, a.head_dim, a.hidden_dim) == (4096, 32, 128, 14336)
    assert (a.n_heads, a.n_kv_heads, a.window_size) == (32, 8, 4096)
    assert (a.context_len, a.vocab_size) == (8192, 32000)
    # dim is split exactly across the query heads
    assert a.n_heads * a.head_dim == a.dim


def test_tiny_keeps_the_ideas():
    a = tiny()
    assert a.n_heads > a.n_kv_heads           # GQA is on
    assert a.window_size < a.context_len      # sliding window actually cuts something


def test_output_has_rms_one():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 64) * 37.0          # big, messy numbers
    y = RMSNorm(64)(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_scale_invariant():
    # Multiplying the input by any positive number gives the same output.
    torch.manual_seed(0)
    x = torch.randn(3, 16)
    norm = RMSNorm(16)
    assert torch.allclose(norm(x), norm(x * 1000.0), atol=1e-5)


def test_matches_formula_by_hand():
    x = torch.tensor([[3.0, 4.0]])            # mean of squares = (9+16)/2 = 12.5
    y = RMSNorm(2, eps=0.0)(x)
    expected = x / torch.sqrt(torch.tensor(12.5))
    assert torch.allclose(y, expected)


def test_weight_is_learnable():
    norm = RMSNorm(8)
    assert norm.weight.requires_grad and norm.weight.shape == (8,)
