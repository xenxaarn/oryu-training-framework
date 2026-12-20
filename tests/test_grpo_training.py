from __future__ import annotations

from types import SimpleNamespace

import torch

from oryu.config import ModelConfig, TrainConfig
from oryu.model import OryuLM
from oryu.reasoning.grpo_train import (
    _policy_update,
    _sample_group,
    completion_log_probs,
    read_reasoning_jsonl,
)
from oryu.train import create_optimizer


class TinyTokenizer:
    special = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}

    def token_to_id(self, token: str):
        return self.special[token]

    def encode(self, text: str):
        ids = [4 + (sum(word.encode()) % 28) for word in text.split()]
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(token) for token in ids if not skip_special_tokens or token not in self.special.values())


def tiny_model() -> OryuLM:
    return OryuLM(
        ModelConfig(
            vocab_size=32,
            block_size=24,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            multiple_of=16,
        )
    )


def test_completion_log_probs_only_covers_completion_tokens() -> None:
    model = tiny_model()
    prompt = [2, 5, 6]
    completion = [7, 8, 3]
    log_probs = completion_log_probs(model, prompt, completion, torch.device("cpu"))
    assert log_probs.shape == (3,)
    assert torch.isfinite(log_probs).all()
    log_probs.sum().backward()
    assert model.token_embeddings.weight.grad is not None


def test_sample_group_returns_rewards_and_group_relative_advantages() -> None:
    model = tiny_model()
    tokenizer = TinyTokenizer()
    samples = _sample_group(
        model, tokenizer, "What is 2 plus 2?", "4", 3, 4, 0.8, 8, torch.device("cpu")
    )
    assert len(samples) == 3
    assert all("reward" in sample and "advantage" in sample for sample in samples)
    assert abs(sum(sample["advantage"] for sample in samples)) < 1e-5


def test_policy_update_changes_parameters() -> None:
    model = tiny_model()
    tokenizer = TinyTokenizer()
    samples = _sample_group(
        model, tokenizer, "Answer this question", "reference", 3, 4, 0.8, 8, torch.device("cpu")
    )
    from oryu.reasoning.grpo_train import _rollout_log_probs

    _rollout_log_probs(model, None, samples, torch.device("cpu"), 0.8, 8)
    # The fake tokenizer cannot produce the reference text, so inject a valid
    # group-normalized reward signal to exercise the optimizer update itself.
    samples[0]["advantage"] = 1.0
    samples[1]["advantage"] = -1.0
    samples[2]["advantage"] = 0.5
    before = model.token_embeddings.weight.detach().clone()
    optimizer = create_optimizer(model, TrainConfig(learning_rate=1e-3, weight_decay=0.0))
    _policy_update(
        model, samples, optimizer, torch.device("cpu"), 0.2, 0.0, 1, 1.0, 0.8, 8
    )
    assert not torch.equal(before, model.token_embeddings.weight.detach())


def test_reasoning_jsonl_schema_accepts_reference_alias(tmp_path) -> None:
    path = tmp_path / "reasoning.jsonl"
    path.write_text('{"prompt":"2+2?","reference":"4"}\n', encoding="utf-8")
    assert read_reasoning_jsonl(path) == [{"prompt": "2+2?", "answer": "4"}]


def test_end_to_end_grpo_run_writes_resumable_checkpoints(tmp_path, monkeypatch) -> None:
    import json
    import sys
    import types

    from oryu.reasoning.grpo_train import run_grpo
    from oryu.train import save_checkpoint

    tokenizer_module = types.ModuleType("oryu.tokenizer")
    tokenizer = TinyTokenizer()
    tokenizer.get_vocab_size = lambda: 32
    tokenizer_module.load_tokenizer = lambda _path: tokenizer
    monkeypatch.setitem(sys.modules, "oryu.tokenizer", tokenizer_module)

    config = tiny_model().config
    base_checkpoint = tmp_path / "base"
    save_checkpoint(tiny_model(), config, base_checkpoint, step=1, validation_loss=4.0)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")
    train_jsonl = tmp_path / "train.jsonl"
    validation_jsonl = tmp_path / "validation.jsonl"
    row = json.dumps({"prompt": "What is two plus two?", "answer": "4"}) + "\n"
    train_jsonl.write_text(row, encoding="utf-8")
    validation_jsonl.write_text(row, encoding="utf-8")

    def scripted_generate(self, input_ids, max_new_tokens, temperature=1.0, top_k=50, eos_token_id=None):
        rows = []
        for index, sequence in enumerate(input_ids):
            token = 4 if index % 2 == 0 else 5
            rows.append(torch.cat([sequence, torch.tensor([token, eos_token_id], device=sequence.device)]))
        return torch.stack(rows)

    monkeypatch.setattr(OryuLM, "generate", scripted_generate)
    best = run_grpo(
        checkpoint_dir=base_checkpoint,
        tokenizer_path=tokenizer_path,
        train_path=train_jsonl,
        validation_path=validation_jsonl,
        output_dir=tmp_path / "grpo-run",
        steps=1,
        prompts_per_step=1,
        group_size=2,
        max_new_tokens=2,
        temperature=0.8,
        top_k=8,
        learning_rate=1e-4,
        kl_coefficient=0.0,
        eval_interval=1,
        device_name="cpu",
    )
    assert (best / "model.safetensors").is_file()
    assert (tmp_path / "grpo-run" / "latest" / "training_state.pt").is_file()
    assert (tmp_path / "grpo-run" / "grpo_summary.json").is_file()

    resumed_best = run_grpo(
        checkpoint_dir=base_checkpoint,
        tokenizer_path=tokenizer_path,
        train_path=train_jsonl,
        validation_path=validation_jsonl,
        output_dir=tmp_path / "grpo-run",
        steps=2,
        prompts_per_step=1,
        group_size=2,
        max_new_tokens=2,
        temperature=0.8,
        top_k=8,
        learning_rate=1e-4,
        kl_coefficient=0.0,
        eval_interval=1,
        device_name="cpu",
        resume=tmp_path / "grpo-run" / "latest",
    )
    assert (resumed_best / "model.safetensors").is_file()
    resumed_state = torch.load(
        tmp_path / "grpo-run" / "latest" / "training_state.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert resumed_state["step"] == 2


def test_policy_update_reports_zero_kl_when_reference_policy_is_disabled() -> None:
    model = tiny_model()
    tokenizer = TinyTokenizer()
    samples = _sample_group(
        model, tokenizer, "Answer this question", "reference", 3, 4, 0.8, 8, torch.device("cpu")
    )
    from oryu.reasoning.grpo_train import _rollout_log_probs

    _rollout_log_probs(model, None, samples, torch.device("cpu"), 0.8, 8)
    assert all(sample["reference_log_probs"] is None for sample in samples)
    for index, sample in enumerate(samples):
        sample["advantage"] = float(index - 1)
    optimizer = create_optimizer(model, TrainConfig(learning_rate=1e-3, weight_decay=0.0))
    _, kl = _policy_update(
        model, samples, optimizer, torch.device("cpu"), 0.2, 0.0, 1, 1.0, 0.8, 8
    )
    assert kl == 0.0
