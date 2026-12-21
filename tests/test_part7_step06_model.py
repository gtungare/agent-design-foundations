import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.config import mistral_7b, tiny
from part7_mistral_from_scratch.model import Transformer, count_params


def test_ids_in_scores_out():
    torch.manual_seed(0)
    model = Transformer(tiny())
    ids = torch.randint(0, 256, (2, 20))
    assert model(ids).shape == (2, 20, 256)


def test_real_model_has_7_24_billion_parameters():
    with torch.device("meta"):                     # shapes only, no memory
        model = Transformer(mistral_7b())
    assert count_params(model) == 7_241_732_096


def test_tiny_model_size():
    assert count_params(Transformer(tiny())) == 820_352


def test_layer_names_match_mistral_reference_checkpoints():
    keys = set(Transformer(tiny()).state_dict())
    for name in ["tok_embeddings.weight", "norm.weight", "output.weight",
                 "layers.0.attention.wq.weight", "layers.0.attention.wk.weight",
                 "layers.0.feed_forward.w1.weight", "layers.0.attention_norm.weight",
                 "layers.0.ffn_norm.weight"]:
        assert name in keys


def test_untrained_model_guesses_uniformly():
    # Before training, the loss is about ln(256) = 5.55: a blind guess.
    torch.manual_seed(0)
    model = Transformer(tiny())
    ids = torch.randint(0, 256, (4, 32))
    loss = torch.nn.functional.cross_entropy(model(ids)[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
    assert 5.0 < loss.item() < 6.5
