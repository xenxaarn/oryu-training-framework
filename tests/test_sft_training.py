from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

from oryu.config import ModelConfig
from oryu.model import OryuLM
from oryu.reasoning.sft import run_sft
from oryu.train import save_checkpoint


class TinyTokenizer:
    _special = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}

    def token_to_id(self, token: str):
        return self._special.get(token)

    def get_vocab_size(self) -> int:
        return 32

    def encode(self, text: str):
        ids = [4 + (sum(word.encode("utf-8")) % 28) for word in text.split()]
        return SimpleNamespace(ids=ids)


def test_sft_end_to_end_checkpoint_and_resume(tmp_path: Path, monkeypatch) -> None:
    tokenizer = TinyTokenizer()
    tokenizer_module = types.ModuleType("oryu.tokenizer")
    tokenizer_module.load_tokenizer = lambda _path: tokenizer
    monkeypatch.setitem(sys.modules, "oryu.tokenizer", tokenizer_module)

    config = ModelConfig(
        vocab_size=32,
        block_size=24,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        multiple_of=16,
    )
    base = tmp_path / "base"
    save_checkpoint(OryuLM(config), config, base, step=1, validation_loss=3.0)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")
    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    rows = [
        {"prompt": "What is two plus two?", "response": "The answer is four."},
        {"prompt": "What is three plus three?", "response": "The answer is six."},
    ]
    payload = "\n".join(json.dumps(row) for row in rows) + "\n"
    train_path.write_text(payload, encoding="utf-8")
    validation_path.write_text(payload, encoding="utf-8")

    output = tmp_path / "sft-run"
    best = run_sft(
        checkpoint_dir=base,
        tokenizer_path=tokenizer_path,
        train_path=train_path,
        validation_path=validation_path,
        output_dir=output,
        steps=1,
        batch_size=1,
        learning_rate=1e-4,
        device_name="cpu",
        eval_interval=1,
    )
    assert (best / "model.safetensors").is_file()
    assert (output / "latest" / "training_state.pt").is_file()
    assert (output / "final" / "model.safetensors").is_file()

    resumed_best = run_sft(
        checkpoint_dir=base,
        tokenizer_path=tokenizer_path,
        train_path=train_path,
        validation_path=validation_path,
        output_dir=output,
        steps=2,
        batch_size=1,
        learning_rate=1e-4,
        device_name="cpu",
        eval_interval=1,
        resume=output / "latest",
    )
    assert (resumed_best / "model.safetensors").is_file()
    assert (output / "latest" / "training_state.pt").is_file()
