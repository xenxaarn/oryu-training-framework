"""Supervised fine-tuning (SFT) for prompt/response JSONL datasets.

Expected JSONL format (one object per line)::

    {"prompt": "Solve 2 + 2.", "response": "4. ..."}

The prompt portion is masked from the loss. Only response tokens (plus EOS) are
optimized. The code is intentionally single-process and intended as a clear
baseline for small experiments, not a distributed training framework.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch.nn.utils import clip_grad_norm_

from oryu.config import ModelConfig, TrainConfig
from oryu.model import OryuLM
from oryu.train import (
    create_optimizer,
    load_training_state,
    save_checkpoint,
    select_device,
    install_termination_handler,
    restore_termination_handler,
    seed_everything,
)


@dataclass(frozen=True)
class SFTExample:
    input_ids: torch.Tensor
    labels: torch.Tensor


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object in {path} line {line_number}.")
            records.append(record)
    if not records:
        raise ValueError(f"No examples found in {path}.")
    return records


def encode_sft_records(
    records: list[dict[str, Any]], tokenizer, block_size: int
) -> list[SFTExample]:
    """Encode records and mask prompt tokens with the standard -100 ignore index."""
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer must contain <bos> and <eos> special tokens.")

    examples: list[SFTExample] = []
    for index, record in enumerate(records, start=1):
        prompt = record.get("prompt")
        response = record.get("response")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Example {index}: 'prompt' must be a non-empty string.")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"Example {index}: 'response' must be a non-empty string.")

        # Encode the prefix and completion separately so the loss boundary is
        # explicit and does not depend on BPE merges across the boundary.
        prefix_text = f"User:\n{prompt.strip()}\n\nAssistant:\n"
        prefix_ids = tokenizer.encode(prefix_text).ids
        response_ids = tokenizer.encode(response.strip()).ids
        if not response_ids:
            raise ValueError(f"Example {index}: response produced no tokens.")

        token_ids = [bos_id, *prefix_ids, *response_ids, eos_id]
        if len(token_ids) - 1 > block_size:
            raise ValueError(
                f"Example {index} requires {len(token_ids) - 1} tokens, exceeding "
                f"block_size={block_size}. Shorten the example or increase the context length."
            )

        inputs = torch.tensor(token_ids[:-1], dtype=torch.long)
        labels = torch.tensor(token_ids[1:], dtype=torch.long)
        # labels[j] predicts token_ids[j + 1]. The first response token is at
        # token_ids[1 + len(prefix_ids)], so labels before that are prompt-only.
        labels[: len(prefix_ids)] = -100
        examples.append(SFTExample(inputs, labels))
    return examples


def load_sft_dataset(path: Path, tokenizer, block_size: int) -> list[SFTExample]:
    return encode_sft_records(_read_jsonl(path), tokenizer, block_size)


def _collate(
    examples: list[SFTExample], pad_token_id: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_length = min(block_size, max(example.input_ids.numel() for example in examples))
    inputs = torch.full(
        (len(examples), batch_length), pad_token_id, dtype=torch.long, device=device
    )
    labels = torch.full((len(examples), batch_length), -100, dtype=torch.long, device=device)
    for row, example in enumerate(examples):
        length = min(batch_length, example.input_ids.numel())
        inputs[row, :length] = example.input_ids[:length].to(device)
        labels[row, :length] = example.labels[:length].to(device)
    return inputs, labels


def _batch_loss(
    model: OryuLM,
    examples: list[SFTExample],
    pad_token_id: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    inputs, labels = _collate(examples, pad_token_id, block_size, device)
    _, loss = model(inputs, labels)
    if loss is None or not torch.isfinite(loss):
        raise RuntimeError("SFT batch produced a missing or non-finite loss.")
    return loss


def _load_base_model(
    checkpoint_dir: Path, tokenizer, device: torch.device
) -> tuple[OryuLM, ModelConfig]:
    config_path = checkpoint_dir / "config.json"
    weights_path = checkpoint_dir / "model.safetensors"
    for required in (config_path, weights_path):
        if not required.is_file():
            raise FileNotFoundError(f"Checkpoint is missing required file: {required}")
    config = ModelConfig.from_file(config_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary size does not match the base checkpoint. "
            "Use the tokenizer that was used during pretraining."
        )
    model = OryuLM(config).to(device)
    state = load_file(str(weights_path), device="cpu")
    incompatible = model.load_state_dict(state, strict=False)
    expected_missing = {"lm_head.weight"}  # tied to token_embeddings.weight
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Base checkpoint does not match this Oryu implementation: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    return model, config


def _evaluate(
    model: OryuLM,
    examples: list[SFTExample],
    pad_token_id: int,
    block_size: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 32,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for start in range(0, min(len(examples), batch_size * max_batches), batch_size):
            batch = examples[start : start + batch_size]
            losses.append(float(_batch_loss(model, batch, pad_token_id, block_size, device)))
    model.train()
    return sum(losses) / max(1, len(losses))


def run_sft(
    checkpoint_dir: Path,
    tokenizer_path: Path,
    train_path: Path,
    validation_path: Path,
    output_dir: Path,
    steps: int = 100,
    batch_size: int = 4,
    learning_rate: float = 5e-5,
    seed: int = 1337,
    device_name: str = "auto",
    eval_interval: int = 25,
    grad_accum_steps: int = 1,
    resume: Path | None = None,
) -> Path:
    """Run resumable single-process SFT on a pre-trained Oryu checkpoint."""
    if (
        steps < 1
        or batch_size < 1
        or eval_interval < 1
        or grad_accum_steps < 1
        or learning_rate <= 0
    ):
        raise ValueError(
            "steps, batch_size, eval_interval and grad_accum_steps must be positive; "
            "learning_rate must be positive."
        )

    if train_path.resolve() == validation_path.resolve():
        raise ValueError("SFT training and validation datasets must be separate files.")

    from oryu.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(tokenizer_path)
    pad_token_id = tokenizer.token_to_id("<pad>")
    if pad_token_id is None:
        raise ValueError("Tokenizer must contain the <pad> special token.")

    seed_everything(seed)
    device = select_device(device_name)
    model, model_config = _load_base_model(checkpoint_dir, tokenizer, device)
    train_examples = load_sft_dataset(train_path, tokenizer, model_config.block_size)
    validation_examples = load_sft_dataset(validation_path, tokenizer, model_config.block_size)
    if not train_examples or not validation_examples:
        raise ValueError("Both SFT training and validation datasets must contain examples.")

    optimizer_config = TrainConfig(
        max_steps=steps,
        learning_rate=learning_rate,
        min_learning_rate=min(learning_rate, learning_rate * 0.1),
        weight_decay=0.1,
    )
    optimizer = create_optimizer(model, optimizer_config)

    if resume is not None:
        run_dir = resume.resolve().parent
        if not run_dir.is_dir():
            raise FileNotFoundError(f"SFT run directory not found: {run_dir}")
        start_step, best_loss, last_validation_loss = load_training_state(
            resume.resolve(), model, model_config, optimizer, device
        )
        if start_step >= steps:
            raise ValueError(
                f"SFT checkpoint is at step {start_step}, but requested steps={steps}. "
                "Increase steps to continue training."
            )
        print(f"Resuming SFT run from step {start_step}: {resume.resolve()}")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"SFT output directory is not empty: {output_dir}. Choose a new directory "
                "or pass --resume with its latest checkpoint."
            )
        run_dir = output_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        start_step = 0
        best_loss = math.inf
        last_validation_loss = math.inf

    run_config = {
        "stage": "supervised_fine_tuning",
        "base_checkpoint": str(checkpoint_dir.resolve()),
        "tokenizer": str(tokenizer_path.resolve()),
        "train_dataset": str(train_path.resolve()),
        "validation_dataset": str(validation_path.resolve()),
        "steps": steps,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum_steps,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(device),
    }
    (run_dir / "sft_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    metrics_path = run_dir / "metrics.csv"
    fieldnames = ["step", "train_loss", "validation_loss", "elapsed_seconds"]
    write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
    start_time = time.time()
    print(f"Device: {device}")
    print(f"Train examples: {len(train_examples):,}")
    print(f"Validation examples: {len(validation_examples):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    try:
        with metrics_path.open("a" if not write_header else "w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for step in range(start_step + 1, steps + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                accumulated_loss = 0.0
                for _ in range(grad_accum_steps):
                    batch = [random.choice(train_examples) for _ in range(batch_size)]
                    loss = _batch_loss(model, batch, pad_token_id, model_config.block_size, device)
                    (loss / grad_accum_steps).backward()
                    accumulated_loss += float(loss.detach().item()) / grad_accum_steps
                clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                should_eval = step % eval_interval == 0 or step == steps
                if should_eval:
                    validation_loss = _evaluate(
                        model,
                        validation_examples,
                        pad_token_id,
                        model_config.block_size,
                        batch_size,
                        device,
                    )
                    last_validation_loss = validation_loss
                    elapsed = time.time() - start_time
                    writer.writerow(
                        {
                            "step": step,
                            "train_loss": accumulated_loss,
                            "validation_loss": validation_loss,
                            "elapsed_seconds": round(elapsed, 2),
                        }
                    )
                    metrics_file.flush()
                    print(
                        f"step {step}/{steps} | train_loss={accumulated_loss:.4f} "
                        f"validation_loss={validation_loss:.4f}"
                    )
                    if validation_loss < best_loss:
                        best_loss = validation_loss
                        _save_sft_checkpoint(model, model_config, run_dir / "best", step, best_loss)
                    save_checkpoint(
                        model,
                        model_config,
                        run_dir / "latest",
                        step,
                        validation_loss,
                        optimizer=optimizer,
                        best_validation_loss=best_loss,
                    )
    except KeyboardInterrupt:
        save_checkpoint(
            model,
            model_config,
            run_dir / "latest",
            step if "step" in locals() else start_step,
            last_validation_loss,
            optimizer=optimizer,
            best_validation_loss=best_loss,
        )
        print(f"SFT interrupted. Resume with --resume {run_dir / 'latest'}")
        raise

    _save_sft_checkpoint(model, model_config, run_dir / "final", steps, last_validation_loss)
    # The `latest` directory remains resumable even after a completed run.
    save_checkpoint(
        model,
        model_config,
        run_dir / "latest",
        steps,
        last_validation_loss,
        optimizer=optimizer,
        best_validation_loss=best_loss,
    )
    (run_dir / "sft_run.txt").write_text(
        "stage: supervised_fine_tuning\n"
        f"base_checkpoint: {checkpoint_dir}\n"
        f"train_examples: {len(train_examples)}\n"
        f"validation_examples: {len(validation_examples)}\n"
        f"steps: {steps}\n"
        f"learning_rate: {learning_rate}\n"
        f"gradient_accumulation_steps: {grad_accum_steps}\n"
        f"seed: {seed}\n"
        f"device: {device}\n"
        f"elapsed_seconds: {time.time() - start_time:.2f}\n"
        f"best_validation_loss: {best_loss:.6f}\n",
        encoding="utf-8",
    )
    return run_dir / "best"

def _save_sft_checkpoint(
    model: OryuLM, config: ModelConfig, output_dir: Path, step: int, validation_loss: float
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }
    save_file(state, str(output_dir / "model.safetensors"))
    config.save_json(output_dir / "config.json")
    (output_dir / "training_summary.txt").write_text(
        f"stage: supervised_fine_tuning\nstep: {step}\n"
        f"validation_loss: {validation_loss:.6f}\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Base pretraining checkpoint directory.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Tokenizer JSON from pretraining.")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sft"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a trusted latest SFT checkpoint.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    previous_sigterm_handler = install_termination_handler()
    try:
        best = run_sft(
            checkpoint_dir=args.checkpoint,
            tokenizer_path=args.tokenizer,
            train_path=args.train_jsonl,
            validation_path=args.validation_jsonl,
            output_dir=args.output_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device_name=args.device,
            eval_interval=args.eval_interval,
            grad_accum_steps=args.grad_accum_steps,
            resume=args.resume,
        )
        print(f"Best SFT checkpoint: {best}")
    finally:
        restore_termination_handler(previous_sigterm_handler)


if __name__ == "__main__":
    main()
