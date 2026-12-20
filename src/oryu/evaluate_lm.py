"""Measure next-token loss and perplexity on the held-out `test.bin` split."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from oryu.config import ModelConfig
from oryu.model import OryuLM
from oryu.train import select_device


def evaluate_language_model(
    checkpoint_dir: Path,
    data_dir: Path,
    output_path: Path,
    batch_size: int = 8,
    batches: int = 100,
    seed: int = 1337,
    device_name: str = "auto",
) -> dict:
    if batch_size < 1 or batches < 1:
        raise ValueError("batch_size and batches must be positive.")
    config_path = checkpoint_dir / "config.json"
    weights_path = checkpoint_dir / "model.safetensors"
    test_path = data_dir / "test.bin"
    for path in (config_path, weights_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation file not found: {path}")
    config = ModelConfig.from_file(config_path)
    if test_path.stat().st_size % np.dtype(np.uint32).itemsize:
        raise ValueError("test.bin size is not aligned to uint32 token IDs.")
    data = np.memmap(test_path, dtype=np.uint32, mode="r")
    if len(data) < config.block_size + 2:
        raise ValueError(
            f"test.bin needs at least {config.block_size + 2} tokens; found {len(data)}."
        )
    device = select_device(device_name)
    model = OryuLM(config).to(device)
    state = load_file(str(weights_path), device="cpu")
    incompatible = model.load_state_dict(state, strict=False)
    if set(incompatible.missing_keys) != {"lm_head.weight"} or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint weights are incompatible: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    with torch.inference_mode():
        for _ in range(batches):
            available = len(data) - config.block_size - 1
            starts = rng.integers(0, available + 1, size=batch_size)
            samples = np.stack(
                [data[start : start + config.block_size + 1] for start in starts]
            ).astype(np.int64, copy=False)
            tensor = torch.from_numpy(samples).to(device)
            _, loss = model(tensor[:, :-1], tensor[:, 1:])
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Evaluation produced a non-finite loss.")
            losses.append(float(loss.float().item()))
    mean_loss = sum(losses) / len(losses)
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = math.inf
    report = {
        "model_family": "Oryu",
        "evaluation_type": "causal_language_model_perplexity",
        "warning": "Perplexity is corpus- and tokenizer-dependent and is not a reasoning benchmark.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_dir.resolve()),
        "test_split": str(test_path.resolve()),
        "device": str(device),
        "seed": seed,
        "batch_size": batch_size,
        "batches": batches,
        "tokens_evaluated": batches * batch_size * config.block_size,
        "mean_cross_entropy_loss": mean_loss,
        "perplexity": perplexity,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Test loss: {mean_loss:.4f}; perplexity: {perplexity:.4f}")
    print(f"Report: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluations/perplexity.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    evaluate_language_model(
        args.checkpoint, args.data_dir, args.output, args.batch_size,
        args.batches, args.seed, args.device,
    )


if __name__ == "__main__":
    main()
