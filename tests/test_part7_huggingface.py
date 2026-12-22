"""Publishing to Hugging Face: the model folder round-trips, and the Space folder is complete.

Nothing is uploaded here; uploading needs your token (see huggingface/publish.py).
"""

import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt
pytest.importorskip("safetensors")    # pip install -r part7_mistral_from_scratch/requirements-real.txt

from part7_mistral_from_scratch.config import tiny
from part7_mistral_from_scratch.huggingface.export import build_model_folder, load_from_folder
from part7_mistral_from_scratch.huggingface.publish import PAGE_FILES, WEIGHT_FILES, build_space_folder
from part7_mistral_from_scratch.model import Transformer


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    torch.manual_seed(0)
    model = Transformer(tiny()).eval()
    out = build_model_folder(tmp_path_factory.mktemp("model"), "https://github.com/x", "https://hf.co/spaces/x",
                             model=model)
    return out, model


def test_model_folder_has_weights_config_and_card(model_dir):
    out, _ = model_dir
    assert {p.name for p in out.iterdir()} == {"model.safetensors", "config.json", "README.md"}


def test_model_card_is_filled_in(model_dir):
    card = (model_dir[0] / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: mit")
    assert "{" + "N_PARAMS}" not in card and "820,352" in card
    assert "arXiv:2310.06825" in card


def test_saved_model_loads_back_identically(model_dir):
    out, model = model_dir
    loaded = load_from_folder(out)
    ids = torch.randint(0, 256, (1, 20))
    with torch.no_grad():
        assert torch.equal(model(ids), loaded(ids))


def test_space_folder_is_a_complete_static_site(model_dir, tmp_path):
    out = build_space_folder(tmp_path / "space", model_dir[0], "someone/some-model")
    for name in PAGE_FILES + WEIGHT_FILES:
        assert (out / name).exists()
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in readme and "app_file: index.html" in readme
    assert "someone/some-model" in (out / "index.html").read_text(encoding="utf-8")
    # The page must load its weights from its own folder, not from another site.
    worker = (out / "worker.js").read_text(encoding="utf-8")
    assert 'fetch("model.safetensors")' in worker and 'fetch("config.json")' in worker
