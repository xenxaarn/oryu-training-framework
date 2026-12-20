"""Launch a two-process CPU torchrun pretraining smoke test and verify DDP checkpoints."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def write_fixture(root: Path) -> tuple[Path, Path]:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "tokenizer.json").write_text("{}", encoding="utf-8")
    (np.arange(96, dtype=np.uint32) % 64).tofile(data / "train.bin")
    (np.arange(64, dtype=np.uint32) % 64).tofile(data / "validation.bin")
    config = data / "tiny.yaml"
    config.write_text(
        '''model:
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
  max_steps: 1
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
''',
        encoding="utf-8",
    )
    return data, config


def run(root: Path) -> None:
    if not torch.distributed.is_available():
        raise RuntimeError("This PyTorch build does not include torch.distributed.")
    data, config = write_fixture(root)
    output = root / "checkpoints"
    worker = ROOT / "scripts" / "_ddp_smoke_worker.py"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(worker),
        str(config),
        str(data),
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    if result.returncode:
        raise RuntimeError(
            "Two-process DDP smoke test failed.\nSTDOUT:\n"
            + result.stdout
            + "\nSTDERR:\n"
            + result.stderr
        )
    run_dirs = list(output.glob("run-*"))
    if len(run_dirs) != 1:
        raise AssertionError(f"Expected one DDP run directory, found {len(run_dirs)}")
    state_path = run_dirs[0] / "latest" / "training_state.pt"
    if not state_path.is_file():
        raise AssertionError(f"DDP resume checkpoint was not written: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if len(state.get("rng_by_rank", [])) != 2:
        raise AssertionError("DDP checkpoint does not contain RNG state for both ranks.")
    for relative in ("best/model.safetensors", "final/model.safetensors"):
        if not (run_dirs[0] / relative).is_file():
            raise AssertionError(f"Missing DDP model checkpoint: {relative}")
    print("Two-process CPU DDP smoke test passed: training, checkpoint, per-rank RNG resume state.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="Keep smoke-test files in this directory.")
    args = parser.parse_args()
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        run(args.work_dir.resolve())
    else:
        # Keep the tiny temp tree until the process exits. Some torch/Gloo builds
        # retain background file handles briefly during interpreter shutdown.
        # The OS temp cleaner can remove it later; this avoids cleanup races.
        run(Path(tempfile.mkdtemp(prefix="oryu-ddp-smoke-")))


if __name__ == "__main__":
    main()
