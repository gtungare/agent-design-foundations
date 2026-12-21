import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.rope import apply_rope, precompute_freqs

HEAD_DIM = 16


def one_token_at(vec, pos, cos, sin):
    """Rotate a single head vector as if it sat at position `pos`."""
    x = vec.view(1, 1, 1, -1)
    return apply_rope(x, cos[pos:pos + 1], sin[pos:pos + 1]).view(-1)


def test_shape_and_dtype_unchanged():
    cos, sin = precompute_freqs(HEAD_DIM, 10)
    x = torch.randn(2, 10, 4, HEAD_DIM)
    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape and y.dtype == x.dtype


def test_position_zero_is_not_rotated():
    cos, sin = precompute_freqs(HEAD_DIM, 4)
    v = torch.randn(HEAD_DIM)
    assert torch.allclose(one_token_at(v, 0, cos, sin), v, atol=1e-6)


def test_rotation_keeps_length():
    # Rotating never stretches a vector, so RoPE changes direction only.
    cos, sin = precompute_freqs(HEAD_DIM, 100)
    v = torch.randn(HEAD_DIM)
    assert torch.isclose(one_token_at(v, 57, cos, sin).norm(), v.norm(), atol=1e-5)


def test_same_token_different_position_differs():
    # This is the whole point: position now changes the vector.
    cos, sin = precompute_freqs(HEAD_DIM, 10)
    v = torch.randn(HEAD_DIM)
    assert not torch.allclose(one_token_at(v, 2, cos, sin), one_token_at(v, 3, cos, sin))


def test_score_depends_only_on_distance():
    # The key property: q at m, k at n -> score depends on m - n only.
    torch.manual_seed(0)
    cos, sin = precompute_freqs(HEAD_DIM, 200)
    q, k = torch.randn(HEAD_DIM), torch.randn(HEAD_DIM)
    s1 = one_token_at(q, 5, cos, sin) @ one_token_at(k, 2, cos, sin)       # distance 3
    s2 = one_token_at(q, 150, cos, sin) @ one_token_at(k, 147, cos, sin)   # distance 3
    s3 = one_token_at(q, 5, cos, sin) @ one_token_at(k, 0, cos, sin)       # distance 5
    assert torch.isclose(s1, s2, atol=1e-4)
    assert not torch.isclose(s1, s3, atol=1e-3)


def test_frequencies_go_from_fast_to_slow():
    cos, sin = precompute_freqs(HEAD_DIM, 2)
    angles_at_pos_1 = torch.atan2(sin[1], cos[1])
    assert torch.isclose(angles_at_pos_1[0], torch.tensor(1.0))           # first pair: 1 radian per step
    assert torch.all(angles_at_pos_1[1:] < angles_at_pos_1[:-1])          # each next pair slower


def test_matches_complex_number_version():
    # Mistral's reference code does the same rotation with complex numbers
    # (pair (a, b) = a + ib, multiplied by e^(i*angle)). We must agree with it,
    # so the real weights load correctly in Step 9.
    torch.manual_seed(1)
    cos, sin = precompute_freqs(HEAD_DIM, 6)
    x = torch.randn(1, 6, 2, HEAD_DIM)
    xc = torch.view_as_complex(x.reshape(1, 6, 2, -1, 2))
    rot = torch.polar(torch.ones_like(cos), torch.atan2(sin, cos))[None, :, None, :]
    expected = torch.view_as_real(xc * rot).flatten(-2)
    assert torch.allclose(apply_rope(x, cos, sin), expected, atol=1e-5)
