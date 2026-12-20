"""Single-process GRPO trainer for answer-verifiable Oryu reasoning tasks.

JSONL schema: {"prompt": "...", "answer": "..."} (or `reference`).
This implementation is intended for controlled experiments on verifiable tasks;
it is not a distributed, large-scale RLHF platform or a general-purpose judge.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from oryu.config import ModelConfig, TrainConfig
from oryu.model import OryuLM
from oryu.reasoning.grpo import grpo_clipped_policy_loss, group_relative_advantages
from oryu.reasoning.rewards import exact_answer_reward
from oryu.reasoning.sft import _load_base_model
from oryu.train import (
    create_optimizer,
    load_training_state,
    save_checkpoint,
    seed_everything,
    select_device,
    install_termination_handler,
    restore_termination_handler,
)


def read_reasoning_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Reasoning JSONL dataset not found: {path}")
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(item, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}.")
            prompt = item.get("prompt")
            answer = item.get("answer", item.get("reference"))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Missing non-empty prompt at {path}:{line_number}.")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Missing non-empty answer/reference at {path}:{line_number}.")
            records.append({"prompt": prompt.strip(), "answer": answer.strip()})
    if not records:
        raise ValueError(f"No reasoning examples found in {path}.")
    return records


def encode_prompt(prompt: str, tokenizer, block_size: int, max_new_tokens: int) -> list[int]:
    bos_id = tokenizer.token_to_id("<bos>")
    if bos_id is None:
        raise ValueError("Tokenizer must contain <bos>.")
    prefix = tokenizer.encode(f"User:\n{prompt.strip()}\n\nAssistant:\n").ids
    max_prompt_tokens = block_size - max_new_tokens
    if max_prompt_tokens < 2:
        raise ValueError("max_new_tokens leaves too little context for the prompt.")
    if len(prefix) + 1 > max_prompt_tokens:
        prefix = prefix[-(max_prompt_tokens - 1) :]
    return [bos_id, *prefix]


def completion_log_probs(
    model: OryuLM,
    prompt_ids: list[int],
    completion_ids: list[int],
    device: torch.device,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """Differentiable token log-probabilities for completion tokens only."""
    if not completion_ids:
        raise ValueError("Completion must contain at least one token.")
    if len(prompt_ids) + len(completion_ids) > model.config.block_size:
        raise ValueError("Prompt plus completion exceeds the model context window.")
    full = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=device)
    input_ids = full[:, :-1]
    targets = full[0, len(prompt_ids) :]
    logits, _ = model(input_ids)
    start = len(prompt_ids) - 1
    completion_logits = logits[0, start : start + len(completion_ids)].float()
    if temperature <= 0:
        raise ValueError("temperature must be positive when computing sampled-policy log probabilities.")
    completion_logits = completion_logits / temperature
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be positive or None.")
        k = min(top_k, completion_logits.size(-1))
        values, _ = torch.topk(completion_logits, k)
        threshold = values[:, [-1]]
        completion_logits = completion_logits.masked_fill(
            completion_logits < threshold, float("-inf")
        )
    token_log_probs = torch.log_softmax(completion_logits, dim=-1)
    return token_log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)


def _trim_after_eos(token_ids: list[int], eos_id: int) -> list[int]:
    try:
        return token_ids[: token_ids.index(eos_id) + 1]
    except ValueError:
        return token_ids


def _sample_group(
    model: OryuLM,
    tokenizer,
    prompt: str,
    answer: str,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    device: torch.device,
) -> list[dict[str, Any]]:
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        raise ValueError("Tokenizer must contain <eos>.")
    prompt_ids = encode_prompt(prompt, tokenizer, model.config.block_size, max_new_tokens)
    prompt_tensor = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            outputs = model.generate(
                prompt_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_token_id=eos_id,
            )
    finally:
        model.train(was_training)

    group: list[dict[str, Any]] = []
    for row in outputs:
        completion = _trim_after_eos(row[len(prompt_ids) :].tolist(), eos_id)
        if not completion:
            completion = [eos_id]
        decoded = tokenizer.decode(completion, skip_special_tokens=True)
        reward = exact_answer_reward(decoded, answer)
        group.append(
            {
                "prompt_ids": prompt_ids,
                "completion_ids": completion,
                "text": decoded,
                "reward": reward,
            }
        )
    rewards = torch.tensor([[item["reward"] for item in group]], dtype=torch.float32)
    advantages = group_relative_advantages(rewards)[0].tolist()
    for item, advantage in zip(group, advantages, strict=True):
        item["advantage"] = float(advantage)
    return group


def _rollout_log_probs(
    policy: OryuLM,
    reference: OryuLM | None,
    samples: list[dict[str, Any]],
    device: torch.device,
    temperature: float,
    top_k: int | None,
) -> None:
    policy_was_training = policy.training
    reference_was_training = reference.training if reference is not None else False
    policy.eval()
    if reference is not None:
        reference.eval()
    try:
        with torch.no_grad():
            for sample in samples:
                old = completion_log_probs(
                    policy, sample["prompt_ids"], sample["completion_ids"], device,
                    temperature=temperature, top_k=top_k,
                )
                sample["old_log_probs"] = old.detach()
                if reference is not None:
                    ref = completion_log_probs(
                        reference, sample["prompt_ids"], sample["completion_ids"], device,
                        temperature=temperature, top_k=top_k,
                    )
                    sample["reference_log_probs"] = ref.detach()
                else:
                    sample["reference_log_probs"] = None
    finally:
        policy.train(policy_was_training)
        if reference is not None:
            reference.train(reference_was_training)


def _policy_update(
    model: OryuLM,
    samples: list[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    clip_range: float,
    kl_coefficient: float,
    ppo_epochs: int,
    grad_clip: float,
    temperature: float,
    top_k: int | None,
) -> tuple[float, float]:
    if not samples:
        raise ValueError("No rollouts were generated for the GRPO update.")
    policy_loss_value = 0.0
    kl_value = 0.0
    model.eval()  # Disable dropout so old/new policy likelihoods are comparable.
    for _ in range(ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_kl = 0.0
        # Backpropagate each completion separately. This keeps activation memory
        # bounded by one sequence instead of retaining every rollout graph.
        for sample in samples:
            new_log_probs = completion_log_probs(
                model, sample["prompt_ids"], sample["completion_ids"], device,
                temperature=temperature, top_k=top_k,
            )
            old_log_probs = sample["old_log_probs"].to(device)
            ref_log_probs = sample.get("reference_log_probs")
            advantage = torch.tensor(
                [sample["advantage"]], dtype=new_log_probs.dtype, device=device
            )
            loss = grpo_clipped_policy_loss(
                new_log_probs.unsqueeze(0),
                old_log_probs.unsqueeze(0),
                advantage,
                torch.ones_like(new_log_probs, dtype=torch.bool).unsqueeze(0),
                clip_range,
            )
            if kl_coefficient > 0.0:
                if ref_log_probs is None:
                    raise RuntimeError(
                        "A reference policy is required when kl_coefficient is positive."
                    )
                diff = ref_log_probs.to(device) - new_log_probs
                # Non-negative k3 approximation to KL(current policy || reference).
                token_kl = torch.exp(diff.clamp(-20.0, 20.0)) - diff - 1.0
                kl = token_kl.mean()
            else:
                kl = new_log_probs.new_zeros(())
            sample_loss = loss + kl_coefficient * kl
            (sample_loss / len(samples)).backward()
            epoch_loss += float(sample_loss.detach().item()) / len(samples)
            epoch_kl += float(kl.detach().item()) / len(samples)
        if grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        policy_loss_value = epoch_loss
        kl_value = epoch_kl
    return policy_loss_value, kl_value


def _evaluate_greedy(
    model: OryuLM,
    tokenizer,
    records: list[dict[str, str]],
    max_new_tokens: int,
    device: torch.device,
    limit: int = 128,
) -> float:
    eos_id = tokenizer.token_to_id("<eos>")
    rewards: list[float] = []
    was_training = model.training
    model.eval()
    try:
        for record in records[:limit]:
            prompt_ids = encode_prompt(
                record["prompt"], tokenizer, model.config.block_size, max_new_tokens
            )
            prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                output = model.generate(
                    prompt, max_new_tokens=max_new_tokens, temperature=0.0,
                    top_k=None, eos_token_id=eos_id,
                )
            completion = _trim_after_eos(output[0, len(prompt_ids) :].tolist(), eos_id)
            text = tokenizer.decode(completion, skip_special_tokens=True)
            rewards.append(exact_answer_reward(text, record["answer"]))
    finally:
        model.train(was_training)
    return sum(rewards) / max(1, len(rewards))


def run_grpo(
    checkpoint_dir: Path,
    tokenizer_path: Path,
    train_path: Path,
    validation_path: Path,
    output_dir: Path,
    steps: int = 100,
    prompts_per_step: int = 2,
    group_size: int = 4,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int | None = 40,
    learning_rate: float = 1e-6,
    clip_range: float = 0.2,
    kl_coefficient: float = 0.02,
    ppo_epochs: int = 1,
    eval_interval: int = 10,
    seed: int = 1337,
    device_name: str = "auto",
    reference_checkpoint: Path | None = None,
    resume: Path | None = None,
) -> Path:
    if min(steps, prompts_per_step, group_size, max_new_tokens, ppo_epochs, eval_interval) < 1:
        raise ValueError("steps, prompts, group size, generation length, PPO epochs and eval interval must be positive.")
    if group_size < 2:
        raise ValueError("GRPO requires at least two completions per prompt.")
    if not 0.0 < clip_range < 1.0 or not 0.0 <= kl_coefficient:
        raise ValueError("clip_range must be in (0, 1) and kl_coefficient must be non-negative.")
    if temperature <= 0 or learning_rate <= 0:
        raise ValueError("temperature and learning_rate must be positive for stochastic rollouts.")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive or None.")

    from oryu.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(tokenizer_path)
    if train_path.resolve() == validation_path.resolve():
        raise ValueError("GRPO training and validation datasets must be separate files.")
    train_records = read_reasoning_jsonl(train_path)
    validation_records = read_reasoning_jsonl(validation_path)
    seed_everything(seed)
    device = select_device(device_name)
    policy, model_config = _load_base_model(checkpoint_dir, tokenizer, device)
    reference = None
    if kl_coefficient > 0:
        reference_path = reference_checkpoint or checkpoint_dir
        reference, _ = _load_base_model(reference_path, tokenizer, device)
        reference.eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)

    optimizer_config = TrainConfig(
        max_steps=steps,
        learning_rate=learning_rate,
        min_learning_rate=learning_rate,
        warmup_steps=0,
        weight_decay=0.0,
    )
    optimizer = create_optimizer(policy, optimizer_config)
    if resume is not None:
        checkpoint = resume.resolve()
        run_dir = checkpoint.parent if checkpoint.name in {"latest", "best", "final"} else checkpoint
        start_step, best_loss, _ = load_training_state(
            checkpoint, policy, model_config, optimizer, device
        )
        best_score = 1.0 - best_loss
        if start_step >= steps:
            raise ValueError(f"GRPO checkpoint is at step {start_step}; requested steps={steps}.")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"GRPO output directory is not empty: {output_dir}. Choose a new directory "
                "or pass --resume with its latest checkpoint."
            )
        run_dir = output_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        start_step = 0
        best_score = -math.inf

    config_record = {
        "stage": "grpo",
        "base_checkpoint": str(checkpoint_dir.resolve()),
        "reference_checkpoint": str((reference_checkpoint or checkpoint_dir).resolve()) if reference else None,
        "train_dataset": str(train_path.resolve()),
        "validation_dataset": str(validation_path.resolve()),
        "steps": steps,
        "prompts_per_step": prompts_per_step,
        "group_size": group_size,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "learning_rate": learning_rate,
        "clip_range": clip_range,
        "kl_coefficient": kl_coefficient,
        "ppo_epochs": ppo_epochs,
        "seed": seed,
        "device": str(device),
    }
    (run_dir / "grpo_config.json").write_text(
        json.dumps(config_record, indent=2) + "\n", encoding="utf-8"
    )
    metrics_path = run_dir / "metrics.csv"
    create_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
    start_time = time.time()
    fieldnames = ["step", "reward_mean", "reward_accuracy", "policy_loss", "kl", "validation_accuracy", "elapsed_seconds"]
    with metrics_path.open("a" if not create_header else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if create_header:
            writer.writeheader()
        try:
            for step in range(start_step + 1, steps + 1):
                sampled_prompts = random.choices(train_records, k=prompts_per_step)
                samples: list[dict[str, Any]] = []
                for record in sampled_prompts:
                    samples.extend(
                        _sample_group(
                            policy, tokenizer, record["prompt"], record["answer"],
                            group_size, max_new_tokens, temperature, top_k, device,
                        )
                    )
                _rollout_log_probs(
                    policy, reference, samples, device, temperature, top_k
                )
                policy_loss, kl = _policy_update(
                    policy, samples, optimizer, device, clip_range,
                    kl_coefficient, ppo_epochs, 1.0, temperature, top_k,
                )
                rewards = [sample["reward"] for sample in samples]
                reward_mean = sum(rewards) / len(rewards)
                reward_accuracy = reward_mean
                validation_accuracy = float("nan")
                if step % eval_interval == 0 or step == steps:
                    validation_accuracy = _evaluate_greedy(
                        policy, tokenizer, validation_records, max_new_tokens, device
                    )
                    if validation_accuracy > best_score:
                        best_score = validation_accuracy
                        save_checkpoint(
                            policy, model_config, run_dir / "best", step,
                            1.0 - validation_accuracy,
                            best_validation_loss=1.0 - validation_accuracy,
                        )
                writer.writerow({
                    "step": step,
                    "reward_mean": reward_mean,
                    "reward_accuracy": reward_accuracy,
                    "policy_loss": policy_loss,
                    "kl": kl,
                    "validation_accuracy": validation_accuracy,
                    "elapsed_seconds": round(time.time() - start_time, 2),
                })
                handle.flush()
                if step % eval_interval == 0 or step == steps:
                    save_checkpoint(
                        policy, model_config, run_dir / "latest", step,
                        1.0 - (validation_accuracy if not math.isnan(validation_accuracy) else best_score),
                        optimizer=optimizer,
                        best_validation_loss=1.0 - best_score,
                    )
                print(
                    f"GRPO step {step}/{steps} reward={reward_mean:.3f} "
                    f"policy_loss={policy_loss:.4f} kl={kl:.4f} "
                    f"validation={validation_accuracy:.3f}"
                )
        except KeyboardInterrupt:
            save_checkpoint(
                policy, model_config, run_dir / "latest", step if "step" in locals() else start_step,
                1.0 - (best_score if best_score != -math.inf else 0.0),
                optimizer=optimizer,
                best_validation_loss=1.0 - (best_score if best_score != -math.inf else 0.0),
            )
            print(f"GRPO interrupted. Resume with --resume {run_dir / 'latest'}")
            raise

    final_validation = _evaluate_greedy(
        policy, tokenizer, validation_records, max_new_tokens, device
    )
    save_checkpoint(
        policy, model_config, run_dir / "final", steps,
        1.0 - final_validation,
        best_validation_loss=1.0 - best_score,
    )
    save_checkpoint(
        policy, model_config, run_dir / "latest", steps,
        1.0 - final_validation,
        optimizer=optimizer,
        best_validation_loss=1.0 - best_score,
    )
    (run_dir / "grpo_summary.json").write_text(
        json.dumps({"steps": steps, "best_validation_exact_accuracy": best_score,
                    "final_validation_exact_accuracy": final_validation,
                    "elapsed_seconds": time.time() - start_time}, indent=2) + "\n",
        encoding="utf-8",
    )
    return run_dir / "best"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Base Oryu SFT or pretraining checkpoint.")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/grpo"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--kl-coefficient", type=float, default=0.02)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reference-checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    previous_sigterm_handler = install_termination_handler()
    try:
        best = run_grpo(
            checkpoint_dir=args.checkpoint,
            tokenizer_path=args.tokenizer,
            train_path=args.train_jsonl,
            validation_path=args.validation_jsonl,
            output_dir=args.output_dir,
            steps=args.steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            learning_rate=args.learning_rate,
            clip_range=args.clip_range,
            kl_coefficient=args.kl_coefficient,
            ppo_epochs=args.ppo_epochs,
            eval_interval=args.eval_interval,
            seed=args.seed,
            device_name=args.device,
            reference_checkpoint=args.reference_checkpoint,
            resume=args.resume,
        )
        print(f"Best GRPO checkpoint: {best}")
    finally:
        restore_termination_handler(previous_sigterm_handler)


if __name__ == "__main__":
    main()
