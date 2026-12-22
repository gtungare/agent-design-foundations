"""Turn the trained tiny model into a Hugging Face model folder.

    checkpoints/tiny.pt  ->  model.safetensors + config.json + README.md (model card)

safetensors is Hugging Face's preferred weight format: it stores only numbers,
so loading it can never run hidden code (a .pt file can).
"""

import json
from dataclasses import asdict
from pathlib import Path

from part7_mistral_from_scratch.config import ModelArgs
from part7_mistral_from_scratch.model import Transformer, count_params
from part7_mistral_from_scratch.train import load_or_train

HERE = Path(__file__).parent


def build_model_folder(out_dir: Path, github_url: str, space_url: str, model: Transformer = None) -> Path:
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model or load_or_train()                           # uses checkpoints/tiny.pt, or trains it

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps(asdict(model.args), indent=2))

    card = (HERE / "model_card.md").read_text(encoding="utf-8")
    card = card.replace("{GITHUB_URL}", github_url).replace("{SPACE_URL}", space_url)
    card = card.replace("{N_PARAMS}", f"{count_params(model):,}")
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    return out_dir


def load_from_folder(folder: Path) -> Transformer:
    """Load a model saved by build_model_folder (used by the Space and the tests)."""
    from safetensors.torch import load_file

    folder = Path(folder)
    args = ModelArgs(**json.loads((folder / "config.json").read_text()))
    model = Transformer(args)
    model.load_state_dict(load_file(str(folder / "model.safetensors")))
    return model.eval()
