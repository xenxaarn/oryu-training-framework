from __future__ import annotations

from oryu.config import ModelConfig
from oryu.model import OryuLM, count_parameters
from oryu.model_info import estimate_parameter_count


def test_parameter_estimate_matches_instantiated_model() -> None:
    config = ModelConfig(
        vocab_size=64,
        block_size=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        multiple_of=16,
    )
    assert estimate_parameter_count(config) == count_parameters(OryuLM(config))
