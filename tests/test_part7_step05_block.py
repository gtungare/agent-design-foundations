import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.block import TransformerBlock
from part7_mistral_from_scratch.config import mistral_7b, tiny
from part7_mistral_from_scratch.feedforward import FeedForward
from part7_mistral_from_scratch.rope import freqs_for_positions


def test_feedforward_widens_then_shrinks():
    ff = FeedForward(tiny())
    assert ff.w1.weight.shape == (384, 128) and ff.w2.weight.shape == (128, 384)
    assert ff(torch.randn(2, 5, 128)).shape == (2, 5, 128)


def test_feedforward_matches_swiglu_formula():
    torch.manual_seed(0)
    ff = FeedForward(tiny())
    x = torch.randn(3, 128)
    expected = ff.w2.weight @ (torch.nn.functional.silu(ff.w1.weight @ x.T) * (ff.w3.weight @ x.T))
    assert torch.allclose(ff(x), expected.T, atol=1e-5)


def test_feedforward_works_per_token():
    # Changing one token never changes another token's output.
    torch.manual_seed(0)
    ff = FeedForward(tiny())
    x = torch.randn(1, 4, 128)
    y = x.clone()
    y[0, 2] = torch.randn(128)
    assert torch.allclose(ff(x)[0, :2], ff(y)[0, :2])


def test_block_keeps_shape_and_has_residuals():
    torch.manual_seed(0)
    block = TransformerBlock(tiny())
    # Zero the two output projections: both halves then add nothing,
    # so the residual connections pass x through unchanged.
    torch.nn.init.zeros_(block.attention.wo.weight)
    torch.nn.init.zeros_(block.feed_forward.w2.weight)
    pos = torch.arange(6)
    cos, sin = freqs_for_positions(pos, 16)
    x = torch.randn(1, 6, 128)
    assert torch.allclose(block(x, cos, sin, pos), x)


def test_real_block_parameter_count():
    with torch.device("meta"):
        block = TransformerBlock(mistral_7b())
    n = sum(p.numel() for p in block.parameters())
    assert n == 218_112_000          # attention 41.9M + feed-forward 176.2M + 2 norms
