"""Upload a prepared Oryu model bundle to Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

_REQUIRED_FILES = (
    "README.md",
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "export_manifest.json",
    "configuration_oryu.py",
    "modeling_oryu.py",
    "modeling_oryu_native.py",
    "tokenization_oryu.py",
)


def push_model_folder(
    folder: Path,
    model_id: str,
    *,
    private: bool = False,
    create_repo: bool = False,
    commit_message: str = "Upload Oryu model",
) -> str:
    """Upload a verified export folder using the caller's cached HF token or HF_TOKEN."""
    if not model_id.strip() or "/" not in model_id.strip():
        raise ValueError("model_id must use the Hugging Face form 'owner/repository'.")
    folder = folder.resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Model upload folder does not exist: {folder}")
    missing = [name for name in _REQUIRED_FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Model upload folder is incomplete; missing: " + ", ".join(missing)
        )

    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise RuntimeError(
            "Hugging Face upload support is optional. Install it with: "
            'python -m pip install -e ".[hub]"'
        ) from error

    api = HfApi()
    if create_repo:
        api.create_repo(
            repo_id=model_id,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
    api.upload_folder(
        folder_path=str(folder),
        repo_id=model_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{model_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="Folder created by oryu-export-hf.")
    parser.add_argument("--model-id", required=True, help="Hub ID, e.g. your-org/Oryu-1B.")
    parser.add_argument("--private", action="store_true", help="Create the repository as private (only with --create-repo).")
    parser.add_argument("--create-repo", action="store_true", help="Create the model repository if needed.")
    parser.add_argument("--commit-message", default="Upload Oryu model")
    args = parser.parse_args()
    url = push_model_folder(
        args.folder,
        args.model_id,
        private=args.private,
        create_repo=args.create_repo,
        commit_message=args.commit_message,
    )
    print(f"Uploaded model: {url}")


if __name__ == "__main__":
    main()
