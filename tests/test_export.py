import json
from pathlib import Path

import pytest

from oryu.export_hf import export_checkpoint


def _write_checkpoint(root: Path, vocab_size: int = 8) -> tuple[Path, Path]:
    checkpoint = root / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": vocab_size,
                "block_size": 16,
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 4,
                "n_kv_heads": 2,
                "multiple_of": 16,
                "dropout": 0.0,
                "norm_eps": 1e-5,
                "rope_theta": 10000.0,
            }
        ),
        encoding="utf-8",
    )
    import torch
    from safetensors.torch import save_file

    from oryu.config import ModelConfig
    from oryu.model import OryuLM

    model_config = ModelConfig(
        vocab_size=vocab_size, block_size=16, d_model=32, n_layers=2,
        n_heads=4, n_kv_heads=2, multiple_of=16,
    )
    model = OryuLM(model_config)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }
    save_file(state, str(checkpoint / "model.safetensors"))
    vocab = {f"token-{index}": index for index in range(vocab_size - 4)}
    vocab.update({"<pad>": vocab_size - 4, "<unk>": vocab_size - 3, "<bos>": vocab_size - 2, "<eos>": vocab_size - 1})
    tokenizer = root / "tokenizer.json"
    tokenizer.write_text(
        json.dumps({"model": {"type": "BPE", "vocab": vocab}, "added_tokens": []}),
        encoding="utf-8",
    )
    return checkpoint, tokenizer


def test_export_creates_hugging_face_upload_bundle(tmp_path: Path) -> None:
    checkpoint, tokenizer = _write_checkpoint(tmp_path)
    output = export_checkpoint(
        checkpoint, tokenizer, tmp_path / "hf-export", "example/oryu-test"
    )

    expected = {
        "README.md",
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_metadata.json",
        "generation_config.json",
        "export_manifest.json",
        "configuration_oryu.py",
        "modeling_oryu.py",
        "modeling_oryu_native.py",
        "tokenization_oryu.py",
        "tokenizer_config.json",
        "special_tokens_map.json",
    }
    assert expected.issubset({path.name for path in output.iterdir()})
    metadata = json.loads((output / "tokenizer_metadata.json").read_text())
    assert metadata["special_tokens"]["<eos>"] == 7
    manifest = json.loads((output / "export_manifest.json").read_text())
    assert "model.safetensors" in manifest["files"]
    assert "AutoModelForCausalLM" in (output / "README.md").read_text()
    config = json.loads((output / "config.json").read_text())
    assert config["model_type"] == "oryu"
    assert config["auto_map"]["AutoModelForCausalLM"] == "modeling_oryu.OryuForCausalLM"
    from safetensors.torch import load_file

    exported_state = load_file(str(output / "model.safetensors"))
    assert "model.token_embeddings.weight" in exported_state


def test_export_rejects_vocab_mismatch(tmp_path: Path) -> None:
    checkpoint, tokenizer = _write_checkpoint(tmp_path, vocab_size=8)
    tokenizer.write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}}}))
    with pytest.raises(ValueError, match="vocabulary"):
        export_checkpoint(checkpoint, tokenizer, tmp_path / "hf", "example/oryu-test")


def test_export_requires_hugging_face_model_id(tmp_path: Path) -> None:
    checkpoint, tokenizer = _write_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="owner/repository"):
        export_checkpoint(checkpoint, tokenizer, tmp_path / "hf", "oryu-test")
