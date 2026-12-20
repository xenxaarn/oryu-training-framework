"""Estimate model size and basic memory floors from a YAML model configuration."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from oryu.config import ModelConfig, load_training_config


def estimate_parameter_count(config: ModelConfig) -> int:
    config.validate()
    head_dim = config.d_model // config.n_heads
    hidden_dim = config.multiple_of * math.ceil((8 * config.d_model / 3) / config.multiple_of)
    embedding = config.vocab_size * config.d_model
    attention_per_layer = (
        2 * config.d_model * config.d_model
        + 2 * config.d_model * config.n_kv_heads * head_dim
    )
    feed_forward_per_layer = 3 * config.d_model * hidden_dim
    norms_per_layer = 2 * config.d_model
    final_norm = config.d_model
    return (
        embedding
        + config.n_layers
        * (attention_per_layer + feed_forward_per_layer + norms_per_layer)
        + final_norm
    )


def describe_model(config: ModelConfig) -> dict[str, int | float | str]:
    parameters = estimate_parameter_count(config)
    return {
        "model_family": "Oryu",
        "parameter_count": parameters,
        "parameters_billions": parameters / 1_000_000_000,
        "vocabulary_size": config.vocab_size,
        "context_length": config.block_size,
        "layers": config.n_layers,
        "hidden_width": config.d_model,
        "attention_heads": config.n_heads,
        "key_value_heads": config.n_kv_heads,
        "weight_storage_gib_fp32": parameters * 4 / (1024**3),
        "weight_storage_gib_bf16": parameters * 2 / (1024**3),
        "adamw_parameter_gradient_moment_floor_gib": parameters * 16 / (1024**3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    model_config, _ = load_training_config(args.config)
    info = describe_model(model_config)
    print(f"Model family: {info['model_family']}")
    print(f"Parameters: {info['parameter_count']:,} ({info['parameters_billions']:.3f}B)")
    print(f"Context: {info['context_length']:,}; vocabulary: {info['vocabulary_size']:,}")
    print(f"BF16 weight storage only: {info['weight_storage_gib_bf16']:.2f} GiB")
    print(
        "AdamW parameter + gradient + two FP32 moment lower bound: "
        f"{info['adamw_parameter_gradient_moment_floor_gib']:.2f} GiB"
    )
    print("These estimates exclude activations, temporary buffers, fragmentation and runtime overhead.")


if __name__ == "__main__":
    main()
