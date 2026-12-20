"""Evaluate Oryu on a held-out JSONL set with deterministic exact-answer scoring.

JSONL schema: {"prompt": "...", "answer": "..."}. The `reference` key is
also accepted. This is a narrow verifiable-task metric, not a general reasoning score.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from oryu.config import ModelConfig
from oryu.model import OryuLM
from oryu.reasoning.rewards import exact_answer_reward, extract_final_answer
from oryu.train import select_device


def read_eval_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")
            prompt = record.get("prompt")
            answer = record.get("answer", record.get("reference"))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Line {line_number}: prompt must be a non-empty string.")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Line {line_number}: answer/reference must be a non-empty string.")
            records.append({"prompt": prompt, "answer": answer})
    if not records:
        raise ValueError("Evaluation dataset contains no usable examples.")
    return records


def load_model(checkpoint_dir: Path, tokenizer_path: Path, device: torch.device):
    # Import lazily so JSONL validation tools remain usable without the tokenizer extra.
    from oryu.tokenizer import load_tokenizer

    config_path = checkpoint_dir / "config.json"
    weights_path = checkpoint_dir / "model.safetensors"
    for required in (config_path, weights_path, tokenizer_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required evaluation asset not found: {required}")
    config = ModelConfig.from_file(config_path)
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the selected checkpoint.")
    model = OryuLM(config).to(device)
    state = load_file(str(weights_path), device="cpu")
    incompatible = model.load_state_dict(state, strict=False)
    if set(incompatible.missing_keys) != {"lm_head.weight"} or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint weights are incompatible: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    model.eval()
    return model, tokenizer


def evaluate(
    checkpoint_dir: Path,
    tokenizer_path: Path,
    dataset_path: Path,
    output_path: Path,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    device_name: str = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    if temperature < 0:
        raise ValueError("temperature cannot be negative.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when provided.")

    records = read_eval_records(dataset_path)
    if limit is not None:
        records = records[:limit]
    device = select_device(device_name)
    model, tokenizer = load_model(checkpoint_dir, tokenizer_path, device)
    eos_id = tokenizer.token_to_id("<eos>")
    results = []
    correct = 0

    # Temperature zero selects greedy decoding; positive values sample.
    decode_temperature = temperature
    with torch.inference_mode():
        for index, record in enumerate(records, 1):
            prompt_text = f"User:\n{record['prompt'].strip()}\n\nAssistant:\n"
            token_ids = tokenizer.encode(prompt_text).ids
            bos_id = tokenizer.token_to_id("<bos>")
            if bos_id is not None and (not token_ids or token_ids[0] != bos_id):
                token_ids = [bos_id, *token_ids]
            if not token_ids:
                raise ValueError(f"Evaluation example {index} encoded to an empty prompt.")
            if len(token_ids) > model.config.block_size:
                if bos_id is not None:
                    token_ids = [bos_id, *token_ids[-(model.config.block_size - 1) :]]
                else:
                    token_ids = token_ids[-model.config.block_size :]
            inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
            generated = model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                temperature=decode_temperature,
                top_k=top_k if top_k > 0 else None,
                eos_token_id=eos_id,
            )[0].tolist()
            completion = tokenizer.decode(generated[len(inputs[0]) :], skip_special_tokens=True)
            reward = exact_answer_reward(completion, record["answer"])
            correct += int(reward == 1.0)
            results.append(
                {
                    "index": index,
                    "prompt": record["prompt"],
                    "reference": record["answer"],
                    "prediction": completion.strip(),
                    "extracted_prediction": extract_final_answer(completion),
                    "exact_match": bool(reward == 1.0),
                }
            )

    report = {
        "project": "Oryu",
        "evaluation_type": "exact_answer_match",
        "warning": (
            "This narrow exact-match score is not a general measure of reasoning, factuality, "
            "or model quality. Review predictions and use a separate untouched test set."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_dir.resolve()),
        "dataset": str(dataset_path.resolve()),
        "device": str(device),
        "decoding": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
        },
        "examples": len(results),
        "exact_matches": correct,
        "exact_match_accuracy": correct / len(results),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exact-match accuracy: {correct}/{len(results)} = {correct / len(results):.2%}")
    print(f"Report: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--dataset-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluations/eval.json"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    evaluate(
        args.checkpoint,
        args.tokenizer,
        args.dataset_jsonl,
        args.output,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.device,
        args.limit,
    )


if __name__ == "__main__":
    main()
