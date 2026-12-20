"""Export a trained Oryu checkpoint as a Hugging Face custom-code model bundle.

The exported model uses ``trust_remote_code=True`` and supports unpadded
single-sequence/equal-length batches. KV-cache and padded-batch support are not
implemented in this architecture version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file

from oryu.config import ModelConfig


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tokenizer_metadata(tokenizer_path: Path, expected_vocab_size: int) -> dict[str, Any]:
    try:
        data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read tokenizer JSON {tokenizer_path}: {error}") from error

    model = data.get("model", {})
    vocabulary = model.get("vocab", {}) if isinstance(model, dict) else {}
    if not isinstance(vocabulary, dict):
        raise ValueError("Tokenizer JSON does not contain a BPE vocabulary mapping.")

    # Depending on tokenizer serialization, special tokens may appear in the
    # BPE vocabulary, the added-token table, or both. Merge before validating.
    token_ids = dict(vocabulary)
    for item in data.get("added_tokens", []):
        if isinstance(item, dict) and isinstance(item.get("content"), str) and isinstance(item.get("id"), int):
            token_ids[item["content"]] = item["id"]
    if len(token_ids) != expected_vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary has {len(token_ids)} entries, but checkpoint expects "
            f"{expected_vocab_size}. Use the tokenizer saved with this checkpoint."
        )

    special_tokens = {name: token_ids.get(name) for name in ("<pad>", "<unk>", "<bos>", "<eos>")}
    missing = [name for name, token_id in special_tokens.items() if token_id is None]
    if missing:
        raise ValueError(f"Tokenizer is missing required special tokens: {', '.join(missing)}")
    return {
        "tokenizer_type": "Oryu byte-level BPE",
        "vocab_size": expected_vocab_size,
        "special_tokens": special_tokens,
    }


def export_checkpoint(
    checkpoint_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    model_id: str,
) -> Path:
    """Copy a verified native checkpoint and tokenizer into a release folder."""
    if not model_id.strip() or "/" not in model_id.strip():
        raise ValueError("model_id must use the Hugging Face form 'owner/repository'.")

    config_path = checkpoint_dir / "config.json"
    weights_path = checkpoint_dir / "model.safetensors"
    for path in (config_path, weights_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required release asset not found: {path}")

    config = ModelConfig.from_file(config_path)
    tokenizer_metadata = _tokenizer_metadata(tokenizer_path, config.vocab_size)
    output_dir.mkdir(parents=True, exist_ok=True)

    native_state = load_file(str(weights_path), device="cpu")
    hf_state = {f"model.{name}": tensor.contiguous() for name, tensor in native_state.items()}
    # The output head is tied to the token embeddings and is recreated by
    # OryuForCausalLM.tie_weights() when the model is loaded.
    save_file(hf_state, str(output_dir / "model.safetensors"))
    shutil.copy2(tokenizer_path, output_dir / "tokenizer.json")
    (output_dir / "tokenizer_metadata.json").write_text(
        json.dumps(tokenizer_metadata, indent=2) + "\n", encoding="utf-8"
    )

    config_data = {
        **config.__dict__,
        "model_type": "oryu",
        "architectures": ["OryuForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_oryu.OryuConfig",
            "AutoModelForCausalLM": "modeling_oryu.OryuForCausalLM",
        },
        "tie_word_embeddings": True,
        "use_cache": False,
        "bos_token_id": tokenizer_metadata["special_tokens"]["<bos>"],
        "eos_token_id": tokenizer_metadata["special_tokens"]["<eos>"],
        "pad_token_id": tokenizer_metadata["special_tokens"]["<pad>"],
    }
    (output_dir / "config.json").write_text(
        json.dumps(config_data, indent=2) + "\n", encoding="utf-8"
    )

    source_dir = Path(__file__).parent / "hf"
    for module_name in (
        "configuration_oryu.py", "modeling_oryu.py",
        "modeling_oryu_native.py", "tokenization_oryu.py",
    ):
        shutil.copy2(source_dir / module_name, output_dir / module_name)

    tokenizer_config = {
        "tokenizer_class": "OryuTokenizer",
        "auto_map": {"AutoTokenizer": [None, "tokenization_oryu.OryuTokenizer"]},
        "tokenizer_file": "tokenizer.json",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "add_bos_token": True,
        "clean_up_tokenization_spaces": False,
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "special_tokens_map.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>", "pad_token": "<pad>"}, indent=2) + "\n",
        encoding="utf-8",
    )
    generation_config = {
        "do_sample": True,
        "temperature": 0.8,
        "top_k": 40,
        "max_new_tokens": 256,
        "eos_token_id": tokenizer_metadata["special_tokens"]["<eos>"],
        "bos_token_id": tokenizer_metadata["special_tokens"]["<bos>"],
        "pad_token_id": tokenizer_metadata["special_tokens"]["<pad>"],
    }
    (output_dir / "generation_config.json").write_text(
        json.dumps(generation_config, indent=2) + "\n", encoding="utf-8"
    )

    model_card = f"""# {model_id}

> **Model family:** Oryu  
> **Model architecture:** Native decoder-only Transformer (RoPE, RMSNorm, GQA, SwiGLU)  
> **Loading:** Hugging Face Transformers custom code (`trust_remote_code=True`)

## Model details

- **Repository:** `{model_id}`
- **Architecture:** `OryuForCausalLM`
- **Configuration:** `config.json`
- **Weights:** `model.safetensors`
- **Tokenizer:** custom fast tokenizer backed by `tokenizer.json`
- **Context length:** {config.block_size:,} tokens
- **Vocabulary:** {config.vocab_size:,} tokens
- **Exported at (UTC):** {datetime.now(timezone.utc).isoformat()}

## Usage

Install compatible versions of `torch`, `transformers` and `safetensors`, then:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{model_id}"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
inputs = tokenizer("Explain why the sky appears blue.", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The current adapter does not implement a KV cache and rejects padded batches. Use one prompt at a time or batches of equal-length, unpadded input sequences. `trust_remote_code=True` executes Python code stored in this model repository; review the repository source before enabling it.

## Training status

Replace this section with the exact training run, dataset versions and provenance, hardware, token counts, training duration, and held-out evaluation results for this checkpoint. Do not claim reasoning capability without documented held-out evaluations.

## License

Choose and verify a separate license for the model weights and tokenizer before making this repository public. The source-code license does not automatically determine the model-weights license.

## Limitations

This model card is an export template, not evidence of model quality. Add actual training details and evaluation results before public release. The model's capabilities depend on its training data, compute and evaluation results.
"""
    (output_dir / "README.md").write_text(model_card, encoding="utf-8")

    manifest_files = sorted(path for path in output_dir.iterdir() if path.is_file())
    manifest = {
        "model_id": model_id,
        "model_family": "Oryu",
        "format": "huggingface-transformers-remote-code",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            path.name: sha256_file(path)
            for path in manifest_files if path.name != "export_manifest.json"
        },
        "warnings": [
            "Custom model code requires trust_remote_code=True; inspect it before enabling.",
            "KV-cache and padded-batch support are not implemented.",
            "Complete the model card and select the model-weight license before public release.",
            "Add actual training and held-out evaluation results before making capability claims.",
        ],
    }
    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="A best/ or final/ checkpoint directory.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="The matching tokenizer.json.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination folder for Hugging Face upload.")
    parser.add_argument("--model-id", required=True, help="Hugging Face ID, e.g. your-org/Oryu-32M.")
    args = parser.parse_args()
    output = export_checkpoint(args.checkpoint, args.tokenizer, args.output_dir, args.model_id)
    print(f"Hugging Face upload folder: {output.resolve()}")
    print("Review README.md, model-weight license, training details and evaluation before publishing.")


if __name__ == "__main__":
    main()
