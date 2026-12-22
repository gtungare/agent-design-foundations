"""Publish the tiny model and the in-browser demo Space to Hugging Face.

    pip install -r part7_mistral_from_scratch/requirements-real.txt
    hf auth login                       # paste a token with WRITE access; it is stored on your machine
    python -m part7_mistral_from_scratch.huggingface.publish --dry-run      # build only, upload nothing
    python -m part7_mistral_from_scratch.huggingface.publish                # build and upload both
    python -m part7_mistral_from_scratch.huggingface.publish --only space   # just the demo

Builds two folders under hf_build/ (git-ignored) and uploads them:
  hf_build/model  ->  huggingface.co/<user>/mistral-from-scratch-tiny     (weights + model card)
  hf_build/space  ->  huggingface.co/spaces/<user>/mistral-from-scratch   (static page, free to host)

The Space is "static": the model runs in the visitor's browser (space/model.js), so no
server and no paid hardware is needed.
"""

import argparse
import shutil
from pathlib import Path

from part7_mistral_from_scratch.huggingface.export import build_model_folder

HERE = Path(__file__).parent
GITHUB_URL = "https://github.com/gtungare/agent-design-foundations/tree/main/part7_mistral_from_scratch"
PAGE_FILES = ["index.html", "model.js", "worker.js", "README.md"]
WEIGHT_FILES = ["model.safetensors", "config.json"]


def build_space_folder(out_dir: Path, model_dir: Path, model_repo: str) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for name in PAGE_FILES:
        text = (HERE / "space" / name).read_text(encoding="utf-8")
        (out_dir / name).write_text(text.replace("gtungare/mistral-from-scratch-tiny", model_repo), encoding="utf-8")
    for name in WEIGHT_FILES:                    # the page loads these from its own folder
        shutil.copy2(Path(model_dir) / name, out_dir / name)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="gtungare", help="Hugging Face user or organisation")
    ap.add_argument("--model-name", default="mistral-from-scratch-tiny")
    ap.add_argument("--space-name", default="mistral-from-scratch")
    ap.add_argument("--only", choices=["model", "space", "both"], default="both")
    ap.add_argument("--private", action="store_true", help="create the repos as private")
    ap.add_argument("--dry-run", action="store_true", help="build the folders but upload nothing")
    ap.add_argument("--out", type=Path, default=Path("hf_build"))
    a = ap.parse_args()

    model_repo = f"{a.user}/{a.model_name}"
    space_repo = f"{a.user}/{a.space_name}"
    space_url = f"https://huggingface.co/spaces/{space_repo}"

    model_dir = build_model_folder(a.out / "model", GITHUB_URL, space_url)
    space_dir = build_space_folder(a.out / "space", model_dir, model_repo)
    print(f"Built {model_dir}  ({', '.join(sorted(p.name for p in model_dir.iterdir()))})")
    print(f"Built {space_dir}  ({', '.join(sorted(p.name for p in space_dir.iterdir()))})")

    if a.dry_run:
        print("\nDry run: nothing uploaded. Look inside hf_build/, then run again without --dry-run.")
        return

    from huggingface_hub import HfApi
    api = HfApi()
    print(f"\nLogged in as: {api.whoami()['name']}")

    if a.only in ("model", "both"):
        api.create_repo(model_repo, repo_type="model", private=a.private, exist_ok=True)
        api.upload_folder(folder_path=str(model_dir), repo_id=model_repo, repo_type="model",
                          commit_message="Tiny Mistral-from-scratch model, weights and card")
        print(f"Model:  https://huggingface.co/{model_repo}")

    if a.only in ("space", "both"):
        api.create_repo(space_repo, repo_type="space", space_sdk="static", private=a.private, exist_ok=True)
        api.upload_folder(folder_path=str(space_dir), repo_id=space_repo, repo_type="space",
                          commit_message="In-browser demo: Mistral from scratch with a rolling-cache check")
        print(f"Space:  {space_url}")


if __name__ == "__main__":
    main()
