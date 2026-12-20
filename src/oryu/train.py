"""Train Oryu from randomly initialized weights, with resumable server training."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import signal
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from tqdm import trange

from oryu.config import ModelConfig, TrainConfig, load_training_config
from oryu.distributed import (
    all_reduce_mean, barrier, broadcast_string, cleanup_distributed,
    gather_objects, initialize_distributed,
)
from oryu.model import OryuLM, count_parameters


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is not available.")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but MPS is not available.")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_precision(requested: str, device: torch.device) -> torch.dtype | None:
    """Resolve mixed precision; mixed precision is intentionally CUDA-only for now."""
    if requested == "no":
        return None
    if device.type != "cuda":
        raise RuntimeError(
            f"precision={requested!r} requires an NVIDIA CUDA device in this release. "
            "Use precision: no on CPU or Apple Metal."
        )
    if requested == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not report BF16 support. Use precision: fp16 or no.")
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported precision: {requested}")


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def install_termination_handler():
    """Install a temporary SIGTERM handler for CLI training processes.

    Returns the previous handler so the CLI can restore process state afterward.
    Library users calling train() directly do not have their signal handlers changed.
    """
    previous = signal.getsignal(signal.SIGTERM)

    def _handle_sigterm(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}; requesting a safe checkpoint.")

    signal.signal(signal.SIGTERM, _handle_sigterm)
    return previous


def restore_termination_handler(previous) -> None:
    """Restore the SIGTERM handler returned by install_termination_handler()."""
    signal.signal(signal.SIGTERM, previous)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    available = len(data) - block_size - 1
    if available < 1:
        raise ValueError(
            f"Dataset has {len(data)} tokens, but block_size={block_size} requires "
            "at least block_size + 2 tokens. Reduce block_size or add more text."
        )
    starts = np.random.randint(0, available + 1, size=batch_size)
    batch = np.stack([data[start : start + block_size + 1] for start in starts])
    batch_tensor = torch.from_numpy(batch.astype(np.int64, copy=False)).to(device)
    return batch_tensor[:, :-1], batch_tensor[:, 1:]


def estimate_loss(
    model: OryuLM,
    train_data: np.ndarray,
    validation_data: np.ndarray,
    train_config: TrainConfig,
    model_config: ModelConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    distributed_context=None,
) -> dict[str, float]:
    model.eval()
    metrics: dict[str, float] = {}
    with torch.no_grad():
        for split_name, data in (("train", train_data), ("validation", validation_data)):
            losses = []
            for _ in range(train_config.eval_iters):
                inputs, targets = get_batch(
                    data, train_config.batch_size, model_config.block_size, device
                )
                with autocast_context(device, amp_dtype):
                    _, loss = model(inputs, targets)
                if loss is not None:
                    losses.append(float(loss.float().item()))
            local_mean = float(np.mean(losses))
            metrics[split_name] = (
                all_reduce_mean(local_mean, distributed_context)
                if distributed_context is not None else local_mean
            )
    model.train()
    return metrics


def learning_rate_at_step(step: int, config: TrainConfig) -> float:
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    decay_steps = max(1, config.max_steps - config.warmup_steps)
    progress = min(1.0, max(0.0, (step - config.warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + cosine * (
        config.learning_rate - config.min_learning_rate
    )


def create_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    decay_parameters = []
    no_decay_parameters = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay_parameters if parameter.dim() >= 2 else no_decay_parameters).append(parameter)
    groups = [
        {"params": decay_parameters, "weight_decay": config.weight_decay},
        {"params": no_decay_parameters, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate, betas=(0.9, 0.95), eps=1e-8)


def _model_state_for_safetensors(model: OryuLM) -> dict[str, torch.Tensor]:
    # The output head is tied to the token embedding; save the shared tensor once.
    return {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }


def _atomic_save_safetensors(state: dict[str, torch.Tensor], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    save_file(state, str(temporary))
    os.replace(temporary, destination)


def _capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    distributed_active = torch.distributed.is_available() and torch.distributed.is_initialized()
    if distributed_active and torch.cuda.is_available():
        cuda_states = [torch.cuda.get_rng_state(torch.cuda.current_device())]
        cuda_state_mode = "local_rank"
    else:
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        cuda_state_mode = "all_devices"
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64)),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": cuda_states,
        "torch_cuda_mode": cuda_state_mode,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(tuple(state["python"]))
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            str(numpy_state["algorithm"]),
            numpy_state["keys"].cpu().numpy().astype(np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state.get("torch_cuda", [])
    if torch.cuda.is_available() and cuda_states:
        if state.get("torch_cuda_mode") == "local_rank":
            if len(cuda_states) != 1:
                raise RuntimeError("Invalid per-rank CUDA RNG state in distributed checkpoint.")
            torch.cuda.set_rng_state(cuda_states[0].cpu(), torch.cuda.current_device())
        else:
            if len(cuda_states) != torch.cuda.device_count():
                raise RuntimeError(
                    "Checkpoint CUDA RNG state count does not match the current GPU count. "
                    "Resume with the same number of GPUs or restart from model weights only."
                )
            torch.cuda.set_rng_state_all(cuda_states)


_active_context = None  # Set by train() while a distributed training run is active.


def save_checkpoint(
    model: OryuLM,
    model_config: ModelConfig,
    output_dir: Path,
    step: int,
    validation_loss: float,
    optimizer: torch.optim.Optimizer | None = None,
    best_validation_loss: float | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    """Save weights on rank zero and gather per-rank RNG state for DDP resumes."""
    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0
    rng_states = gather_objects(_capture_rng_state(), _active_context) if optimizer is not None and _active_context is not None else None
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = model.module if hasattr(model, "module") else model
        _atomic_save_safetensors(
            _model_state_for_safetensors(unwrapped), output_dir / "model.safetensors"
        )
        model_config.save_json(output_dir / "config.json")
        summary = (
            f"training_step: {step}\n"
            f"validation_loss: {validation_loss:.6f}\n"
            f"best_validation_loss: {best_validation_loss if best_validation_loss is not None else validation_loss:.6f}\n"
        )
        (output_dir / "training_summary.txt").write_text(summary, encoding="utf-8")

        if optimizer is not None:
            state = {
                "step": int(step),
                "validation_loss": float(validation_loss),
                "best_validation_loss": float(
                    validation_loss if best_validation_loss is None else best_validation_loss
                ),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else {},
            }
            if rng_states is not None and len(rng_states) > 1:
                state["rng_by_rank"] = rng_states
            else:
                state["rng"] = rng_states[0] if rng_states else _capture_rng_state()
            temporary = output_dir / "training_state.pt.tmp"
            torch.save(state, temporary)
            os.replace(temporary, output_dir / "training_state.pt")
    if is_distributed:
        torch.distributed.barrier()


def _load_model_weights(model: OryuLM, checkpoint_dir: Path) -> None:
    weights_path = checkpoint_dir / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")
    state = load_file(str(weights_path), device="cpu")
    incompatible = model.load_state_dict(state, strict=False)
    expected_missing = {"lm_head.weight"}  # tied to token_embeddings.weight
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint does not match this Oryu model implementation: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )


def load_training_state(
    checkpoint_dir: Path,
    model: OryuLM,
    model_config: ModelConfig,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[int, float, float]:
    """Restore model, optimizer and RNG state from a trusted Oryu `latest` checkpoint."""
    config_path = checkpoint_dir / "config.json"
    state_path = checkpoint_dir / "training_state.pt"
    if not config_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(
            f"{checkpoint_dir} is not resumable: expected config.json and training_state.pt."
        )
    saved_config = ModelConfig.from_file(config_path)
    if saved_config != model_config:
        raise ValueError("Resume checkpoint model configuration differs from the requested run.")

    _load_model_weights(model, checkpoint_dir)
    # weights_only=True restricts loading to tensors and primitive container values.
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    if "rng_by_rank" in state:
        distributed_active = torch.distributed.is_available() and torch.distributed.is_initialized()
        current_rank = torch.distributed.get_rank() if distributed_active else 0
        current_world_size = torch.distributed.get_world_size() if distributed_active else 1
        rank_states = state["rng_by_rank"]
        if len(rank_states) != current_world_size:
            raise RuntimeError(
                f"Checkpoint contains RNG states for {len(rank_states)} ranks, but this run "
                f"uses {current_world_size}. Resume with the original world size to preserve "
                "per-rank RNG continuation; otherwise start a new run from model weights."
            )
        _restore_rng_state(rank_states[current_rank])
    else:
        _restore_rng_state(state["rng"])
    return (
        int(state["step"]),
        float(state["best_validation_loss"]),
        float(state["validation_loss"]),
    )


def train(
    config_path: Path,
    data_dir: Path,
    output_dir: Path,
    resume: Path | None = None,
) -> None:
    """Run causal pretraining on one GPU or torchrun DistributedDataParallel."""
    global _active_context
    model_config, train_config = load_training_config(config_path)
    context = initialize_distributed(train_config.device)
    _active_context = context
    try:
        seed_everything(train_config.seed + context.rank)
        device = context.device
        amp_dtype = resolve_precision(train_config.precision, device)

        tokenizer_path = data_dir / "tokenizer.json"
        train_path = data_dir / "train.bin"
        validation_path = data_dir / "validation.bin"
        for required in (tokenizer_path, train_path, validation_path):
            if not required.is_file():
                raise FileNotFoundError(
                    f"Required file not found: {required}. Run oryu-prepare first."
                )

        from oryu.tokenizer import load_tokenizer

        tokenizer = load_tokenizer(tokenizer_path)
        model_config.vocab_size = tokenizer.get_vocab_size()
        model_config.validate()
        if train_path.stat().st_size % np.dtype(np.uint32).itemsize:
            raise ValueError("train.bin size is not aligned to uint32 token IDs.")
        if validation_path.stat().st_size % np.dtype(np.uint32).itemsize:
            raise ValueError("validation.bin size is not aligned to uint32 token IDs.")
        train_data = np.memmap(train_path, dtype=np.uint32, mode="r")
        validation_data = np.memmap(validation_path, dtype=np.uint32, mode="r")

        raw_model = OryuLM(model_config).to(device)
        optimizer = create_optimizer(raw_model, train_config)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

        if resume is not None:
            checkpoint_dir = resume.resolve()
            if not checkpoint_dir.is_dir():
                raise FileNotFoundError(f"Resume checkpoint directory not found: {checkpoint_dir}")
            run_dir = checkpoint_dir.parent if checkpoint_dir.name in {"latest", "best", "final"} else checkpoint_dir
            completed_steps, best_validation_loss, last_validation_loss = load_training_state(
                checkpoint_dir, raw_model, model_config, optimizer, device, scaler
            )
            if completed_steps >= train_config.max_steps:
                raise ValueError(
                    f"Checkpoint already completed {completed_steps} steps, but max_steps="
                    f"{train_config.max_steps}. Increase max_steps in the config to continue."
                )
            run_dir_value = str(run_dir)
        else:
            run_dir_value = (
                str(output_dir / datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S-%f-UTC"))
                if context.is_main else None
            )
            run_dir_value = broadcast_string(run_dir_value, context)
            run_dir = Path(run_dir_value)
            if context.is_main:
                run_dir.mkdir(parents=True, exist_ok=False)
            completed_steps = 0
            best_validation_loss = float("inf")
            last_validation_loss = float("inf")
        barrier(context)

        if context.enabled:
            if device.type == "cuda":
                model = DistributedDataParallel(
                    raw_model, device_ids=[context.local_rank], output_device=context.local_rank,
                    broadcast_buffers=False,
                )
            else:
                model = DistributedDataParallel(raw_model, broadcast_buffers=False)
        else:
            model = raw_model

        metrics_path = run_dir / "metrics.csv"
        if context.is_main:
            run_metadata = {
                "project": "Oryu Training Framework",
                "model_family": "Oryu",
                "model": model_config.__dict__,
                "training": train_config.__dict__,
                "device": str(device),
                "precision": train_config.precision,
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "world_size": context.world_size,
                "train_tokens": int(len(train_data)),
                "validation_tokens": int(len(validation_data)),
                "tokenizer_path": str(tokenizer_path.resolve()),
                "resumed_from": str(resume.resolve()) if resume else None,
                "effective_global_batch_size": train_config.batch_size * train_config.grad_accum_steps * context.world_size,
            }
            (run_dir / "run_config.json").write_text(
                json.dumps(run_metadata, indent=2, default=str) + "\n", encoding="utf-8"
            )
            print(f"Device: {device}; ranks: {context.world_size}; precision: {train_config.precision}")
            print(f"Parameters: {count_parameters(raw_model):,}; vocabulary: {model_config.vocab_size:,}")
            print(f"Run directory: {run_dir}")
            print(
                "Effective global batch size: "
                f"{train_config.batch_size * train_config.grad_accum_steps * context.world_size}"
            )
        barrier(context)

        fieldnames = [
            "step", "learning_rate", "train_loss", "validation_loss", "tokens_seen", "elapsed_seconds"
        ]
        write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
        mode = "a" if not write_header else "w"
        start_time = time.time()
        last_completed_step = completed_steps

        try:
            metrics_handle = metrics_path.open(mode, newline="", encoding="utf-8") if context.is_main else None
            writer = csv.DictWriter(metrics_handle, fieldnames=fieldnames) if metrics_handle else None
            if writer and write_header:
                writer.writeheader()
            iterator = (
                trange(completed_steps, train_config.max_steps, desc="Oryu pretraining", unit="step")
                if context.is_main else range(completed_steps, train_config.max_steps)
            )
            for step in iterator:
                learning_rate = learning_rate_at_step(step, train_config)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.zero_grad(set_to_none=True)
                local_accumulated_loss = 0.0

                for micro_step in range(train_config.grad_accum_steps):
                    inputs, targets = get_batch(
                        train_data, train_config.batch_size, model_config.block_size, device
                    )
                    sync_context = (
                        model.no_sync()
                        if context.enabled and micro_step < train_config.grad_accum_steps - 1
                        else nullcontext()
                    )
                    with sync_context:
                        with autocast_context(device, amp_dtype):
                            _, loss = model(inputs, targets)
                        if loss is None:
                            raise RuntimeError("Model did not return a training loss.")
                        scaled_loss = loss / train_config.grad_accum_steps
                        scaler.scale(scaled_loss).backward()
                    local_accumulated_loss += float(loss.detach().float().item()) / train_config.grad_accum_steps

                if amp_dtype == torch.float16:
                    scaler.unscale_(optimizer)
                if train_config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                last_completed_step = step + 1
                mean_train_loss = all_reduce_mean(local_accumulated_loss, context)
                if context.is_main:
                    iterator.set_postfix(loss=f"{mean_train_loss:.4f}", lr=f"{learning_rate:.2e}")

                should_evaluate = (last_completed_step % train_config.eval_interval == 0) or (
                    last_completed_step == train_config.max_steps
                )
                if should_evaluate:
                    losses = estimate_loss(
                        model, train_data, validation_data, train_config, model_config,
                        device, amp_dtype, context,
                    )
                    last_validation_loss = losses["validation"]
                    elapsed = time.time() - start_time
                    tokens_seen = last_completed_step * train_config.batch_size * (
                        train_config.grad_accum_steps * model_config.block_size * context.world_size
                    )
                    if writer:
                        writer.writerow({
                            "step": last_completed_step,
                            "learning_rate": learning_rate,
                            "train_loss": losses["train"],
                            "validation_loss": last_validation_loss,
                            "tokens_seen": tokens_seen,
                            "elapsed_seconds": round(elapsed, 2),
                        })
                        metrics_handle.flush()
                        print(
                            f"step {last_completed_step}: train={losses['train']:.4f}, "
                            f"validation={last_validation_loss:.4f}, tokens_seen={tokens_seen:,}"
                        )
                    if last_validation_loss < best_validation_loss:
                        best_validation_loss = last_validation_loss
                        save_checkpoint(
                            raw_model, model_config, run_dir / "best", last_completed_step,
                            last_validation_loss, best_validation_loss=best_validation_loss,
                        )
                should_checkpoint = (
                    last_completed_step % train_config.save_interval_steps == 0
                    or last_completed_step == train_config.max_steps
                )
                if should_checkpoint:
                    save_checkpoint(
                        raw_model, model_config, run_dir / "latest", last_completed_step,
                        last_validation_loss, optimizer=optimizer,
                        best_validation_loss=best_validation_loss, scaler=scaler,
                    )
            if metrics_handle:
                metrics_handle.close()
        except KeyboardInterrupt:
            optimizer.zero_grad(set_to_none=True)
            save_checkpoint(
                raw_model, model_config, run_dir / "latest", last_completed_step,
                last_validation_loss, optimizer=optimizer,
                best_validation_loss=best_validation_loss, scaler=scaler,
            )
            if context.is_main:
                print(f"Interrupted safely. Resume with --resume {run_dir / 'latest'}")
            raise

        save_checkpoint(
            raw_model, model_config, run_dir / "final", train_config.max_steps,
            last_validation_loss, best_validation_loss=best_validation_loss,
        )
        save_checkpoint(
            raw_model, model_config, run_dir / "latest", train_config.max_steps,
            last_validation_loss, optimizer=optimizer,
            best_validation_loss=best_validation_loss, scaler=scaler,
        )
        if context.is_main:
            print(f"Training complete. Best validation loss: {best_validation_loss:.4f}")
            print(f"Best model checkpoint: {run_dir / 'best'}")
            print(f"Resume checkpoint: {run_dir / 'latest'}")
    finally:
        _active_context = None
        cleanup_distributed(context)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from a trusted Oryu latest checkpoint directory.",
    )
    args = parser.parse_args()
    previous_sigterm_handler = install_termination_handler()
    try:
        train(args.config, args.data_dir, args.output_dir, resume=args.resume)
    finally:
        restore_termination_handler(previous_sigterm_handler)


if __name__ == "__main__":
    main()
