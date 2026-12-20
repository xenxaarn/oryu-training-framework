"""Configuration objects and YAML/JSON loading helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 512
    block_size: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    multiple_of: int = 64
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10_000.0

    def validate(self) -> None:
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be at least 4 (including special tokens).")
        if self.block_size < 2:
            raise ValueError("block_size must be at least 2.")
        if self.d_model <= 0 or self.n_layers <= 0:
            raise ValueError("d_model and n_layers must be positive.")
        if self.multiple_of <= 0:
            raise ValueError("multiple_of must be positive.")
        if self.norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("norm_eps and rope_theta must be positive.")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads for grouped-query attention.")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("The attention head dimension must be even for rotary embeddings.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown model config fields: {', '.join(sorted(unknown))}")
        config = cls(**values)
        config.validate()
        return config

    @classmethod
    def from_file(cls, path: str | Path) -> "ModelConfig":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            if path.suffix.lower() in {".yaml", ".yml"}:
                values = yaml.safe_load(handle) or {}
            else:
                values = json.load(handle)
        if not isinstance(values, dict):
            raise ValueError("Model configuration must be a mapping/object.")
        return cls.from_dict(values)

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 100
    eval_interval: int = 20
    eval_iters: int = 10
    save_interval_steps: int = 1000
    precision: str = "no"
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 5
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"

    def validate(self) -> None:
        if self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be positive.")
        if (
            self.max_steps < 1
            or self.eval_interval < 1
            or self.eval_iters < 1
            or self.save_interval_steps < 1
        ):
            raise ValueError(
                "max_steps, eval_interval, eval_iters and save_interval_steps must be positive."
            )
        if self.precision not in {"no", "bf16", "fp16"}:
            raise ValueError("precision must be one of: no, bf16, fp16.")
        if self.learning_rate <= 0 or self.min_learning_rate < 0:
            raise ValueError("Learning rates must be valid positive values.")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate.")
        if self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ValueError("warmup_steps must be between zero and max_steps.")
        if self.weight_decay < 0 or self.grad_clip < 0:
            raise ValueError("weight_decay and grad_clip cannot be negative.")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "TrainConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown training config fields: {', '.join(sorted(unknown))}")
        config = cls(**values)
        config.validate()
        return config


def load_training_config(path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    with Path(path).open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    if not isinstance(values, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")
    model_values = values.get("model", {})
    train_values = values.get("training", {})
    if not isinstance(model_values, dict) or not isinstance(train_values, dict):
        raise ValueError("'model' and 'training' sections must be mappings.")
    return ModelConfig.from_dict(model_values), TrainConfig.from_dict(train_values)
