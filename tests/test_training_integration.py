from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch


def _install_fake_tokenizer() -> None:
    module = types.ModuleType("oryu.tokenizer")

    class FakeTokenizer:
        def get_vocab_size(self):
            return 64

    module.load_tokenizer = lambda _path: FakeTokenizer()
    sys.modules["oryu.tokenizer"] = module


def _write_training_fixture(root: Path, max_steps: int = 1) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    np.arange(96, dtype=np.uint32).__mod__(64).tofile(root / "train.bin")
    np.arange(64, dtype=np.uint32).__mod__(64).tofile(root / "validation.bin")
    config = f'''
model:
  vocab_size: 64
  block_size: 8
  d_model: 16
  n_layers: 1
  n_heads: 2
  n_kv_heads: 1
  multiple_of: 8
  dropout: 0.0
  norm_eps: 0.00001
  rope_theta: 10000.0
training:
  batch_size: 1
  grad_accum_steps: 1
  max_steps: {max_steps}
  eval_interval: 1
  eval_iters: 1
  save_interval_steps: 1
  precision: "no"
  learning_rate: 0.001
  min_learning_rate: 0.0001
  warmup_steps: 0
  weight_decay: 0.0
  grad_clip: 1.0
  seed: 13
  device: cpu
'''
    (root / "tiny.yaml").write_text(config, encoding="utf-8")


def test_single_process_pretraining_and_resume_uses_run_parent(tmp_path: Path) -> None:
    _install_fake_tokenizer()
    from oryu.train import train

    data = tmp_path / "data"
    _write_training_fixture(data, max_steps=1)
    output = tmp_path / "checkpoints"
    train(data / "tiny.yaml", data, output)
    run_dirs = list(output.glob("run-*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "latest" / "training_state.pt").is_file()
    assert (run_dir / "best" / "model.safetensors").is_file()
    assert (run_dir / "final" / "model.safetensors").is_file()

    # Resume with a larger max_steps value and verify that output remains in
    # the original run directory rather than nesting latest/latest.
    _write_training_fixture(data, max_steps=2)
    train(data / "tiny.yaml", data, output, resume=run_dir / "latest")
    assert not (run_dir / "latest" / "latest").exists()
    assert (run_dir / "final" / "model.safetensors").is_file()
    assert len(list(output.glob("run-*"))) == 1


