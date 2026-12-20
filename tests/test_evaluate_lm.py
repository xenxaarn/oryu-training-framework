from __future__ import annotations

import numpy as np

from oryu.config import ModelConfig
from oryu.evaluate_lm import evaluate_language_model
from oryu.model import OryuLM
from oryu.train import save_checkpoint


def test_language_model_test_split_evaluation(tmp_path) -> None:
    config = ModelConfig(
        vocab_size=16,
        block_size=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        multiple_of=8,
    )
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(OryuLM(config), config, checkpoint, step=1, validation_loss=2.0)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.arange(100, dtype=np.uint32).__mod__(16).tofile(data_dir / "test.bin")
    report = evaluate_language_model(
        checkpoint, data_dir, tmp_path / "report.json", batch_size=2, batches=2, device_name="cpu"
    )
    assert report["tokens_evaluated"] == 32
    assert report["perplexity"] > 0
    assert (tmp_path / "report.json").is_file()
