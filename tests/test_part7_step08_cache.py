import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.cache import RollingKVCache
from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.model import Transformer, generate


def model_with(window):
    torch.manual_seed(0)
    args = ModelArgs(dim=32, n_layers=3, head_dim=8, hidden_dim=64, n_heads=4, n_kv_heads=2,
                     window_size=window, context_len=64, vocab_size=50)
    return Transformer(args).eval()


def incremental(model, ids, chunks):
    """Feed ids through the cache in the given chunk sizes, then one by one."""
    cache = model.make_cache(1, max_len=ids.shape[1])
    outs, pos = [], 0
    for size in chunks:
        outs.append(model(ids[:, pos:pos + size], pos, cache))
        pos += size
    while pos < ids.shape[1]:
        outs.append(model(ids[:, pos:pos + 1], pos, cache))
        pos += 1
    return torch.cat(outs, dim=1), cache


@pytest.mark.parametrize("chunks", [[8], [8, 8, 8], [3, 8, 5], []])
def test_rolling_cache_gives_identical_scores_to_full_attention(chunks):
    # The paper's claim: the fixed-size cache doesn't change the model's output.
    model = model_with(window=8)
    ids = torch.randint(0, 50, (1, 40))
    with torch.no_grad():
        full = model(ids)
        inc, _ = incremental(model, ids, chunks)
    assert torch.allclose(full, inc, atol=1e-5)


def test_cache_memory_stays_at_window_size():
    model = model_with(window=8)
    ids = torch.randint(0, 50, (1, 40))
    with torch.no_grad():
        _, cache = incremental(model, ids, [8])
    assert cache[0].k.shape[1] == 8                       # 8 slots, not 40
    assert sorted(cache[0].pos.tolist()) == list(range(32, 40))   # holds the last 8 positions


def test_slot_is_position_mod_window():
    c = RollingKVCache(size=4, batch=1, n_kv_heads=1, head_dim=2)
    for p in range(6):
        c.update(torch.full((1, 1, 1, 2), float(p)), torch.zeros(1, 1, 1, 2), torch.tensor([p]))
    assert c.pos.tolist() == [4, 5, 2, 3]                 # positions 4 and 5 overwrote 0 and 1
    assert c.k[0, :, 0, 0].tolist() == [4.0, 5.0, 2.0, 3.0]


def test_no_window_cache_matches_too():
    model = model_with(window=None)
    ids = torch.randint(0, 50, (1, 30))
    with torch.no_grad():
        full = model(ids)
        inc, cache = incremental(model, ids, [10])
    assert torch.allclose(full, inc, atol=1e-5)
    assert cache[0].k.shape[1] == 30                      # without a window, one slot per token


def test_generate_same_text_with_and_without_cache():
    model = model_with(window=8)
    prompt = torch.randint(0, 50, (20,)).tolist()
    assert generate(model, prompt, 25, use_cache=True) == generate(model, prompt, 25, use_cache=False)
