from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

from oryu.config import ModelConfig
from oryu.model import OryuLM
from oryu.train import save_checkpoint


class StubTokenizer:
    def token_to_id(self, token: str):
        return {"<bos>": 2, "<eos>": 3}.get(token)

    def get_vocab_size(self):
        return 32

    def encode(self, _text: str):
        return SimpleNamespace(ids=[8, 9])

    def decode(self, ids, skip_special_tokens=True):
        special = {2, 3}
        visible = [str(token) for token in ids if not skip_special_tokens or token not in special]
        return " ".join(visible)


def test_generation_cli_adds_bos_and_returns_only_completion(tmp_path: Path, monkeypatch) -> None:
    tokenizer = StubTokenizer()
    tokenizer_module = types.ModuleType("oryu.tokenizer")
    tokenizer_module.load_tokenizer = lambda _path: tokenizer
    monkeypatch.setitem(sys.modules, "oryu.tokenizer", tokenizer_module)
    module = importlib.import_module("oryu.generate")

    config = ModelConfig(
        vocab_size=32,
        block_size=16,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        multiple_of=16,
    )
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(OryuLM(config), config, checkpoint, step=1, validation_loss=2.0)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")

    captured = {}

    def fake_generate(self, input_ids, max_new_tokens, temperature=1.0, top_k=50, eos_token_id=None):
        captured["input_ids"] = input_ids.detach().cpu().tolist()[0]
        completion = torch.tensor([[12, 3]], dtype=torch.long, device=input_ids.device)
        return torch.cat((input_ids, completion), dim=1)

    monkeypatch.setattr(OryuLM, "generate", fake_generate)
    result = module.generate(
        checkpoint, tokenizer_path, "hello", 2, 0.8, 5, "cpu", chat_format=False
    )

    assert captured["input_ids"] == [2, 8, 9]
    assert result == "12"
