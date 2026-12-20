import numpy as np
import pytest
import torch

from oryu.config import ModelConfig, TrainConfig, load_training_config
from oryu.model import OryuLM, count_parameters


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        block_size=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        multiple_of=16,
    )


def test_forward_and_loss() -> None:
    model = OryuLM(tiny_config())
    tokens = torch.randint(0, 64, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 64)
    assert loss is not None and torch.isfinite(loss)


def test_backward_produces_gradients() -> None:
    model = OryuLM(tiny_config())
    tokens = torch.randint(0, 64, (2, 12))
    _, loss = model(tokens, tokens)
    assert loss is not None
    loss.backward()
    assert model.layers[0].attention.q_proj.weight.grad is not None


def test_generation_appends_tokens() -> None:
    model = OryuLM(tiny_config())
    prompt = torch.randint(0, 64, (1, 5))
    result = model.generate(prompt, max_new_tokens=4, top_k=8)
    assert result.shape == (1, 9)


def test_parameter_count_is_positive() -> None:
    assert count_parameters(OryuLM(tiny_config())) > 0


def test_rejects_overlong_sequence() -> None:
    model = OryuLM(tiny_config())
    tokens = torch.randint(0, 64, (1, 17))
    try:
        model(tokens)
    except ValueError as error:
        assert "exceeds block_size" in str(error)
    else:
        raise AssertionError("Expected overlong sequence to fail.")


def test_generation_rejects_invalid_top_k() -> None:
    model = OryuLM(tiny_config())
    prompt = torch.randint(0, 64, (1, 5))
    try:
        model.generate(prompt, max_new_tokens=1, top_k=0)
    except ValueError as error:
        assert "top_k" in str(error)
    else:
        raise AssertionError("Expected invalid top_k to fail.")


def test_tiny_training_preset_loads() -> None:
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"
    model_config, train_config = load_training_config(config_path)
    assert model_config.block_size == 128
    assert train_config.max_steps == 100


def test_server_training_preset_loads_with_bf16() -> None:
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[1] / "configs" / "server-32m-bf16.yaml"
    model_config, train_config = load_training_config(config_path)
    assert model_config.d_model == 512
    assert model_config.n_layers == 8
    assert train_config.precision == "bf16"


def test_train_config_rejects_minimum_lr_above_peak_lr() -> None:
    try:
        TrainConfig(learning_rate=1e-4, min_learning_rate=2e-4).validate()
    except ValueError as error:
        assert "cannot exceed" in str(error)
    else:
        raise AssertionError("Expected invalid learning-rate configuration to fail.")


def test_resumable_checkpoint_restores_optimizer_and_rng(tmp_path) -> None:
    import random

    from oryu.train import create_optimizer, load_training_state, save_checkpoint

    config = tiny_config()
    model = OryuLM(config)
    optimizer = create_optimizer(model, TrainConfig())
    checkpoint = tmp_path / "latest"
    save_checkpoint(
        model,
        config,
        checkpoint,
        step=12,
        validation_loss=2.5,
        optimizer=optimizer,
        best_validation_loss=2.4,
    )

    expected_python = random.getstate()
    expected_numpy = np.random.get_state()
    expected_torch = torch.get_rng_state().clone()

    restored_model = OryuLM(config)
    restored_optimizer = create_optimizer(restored_model, TrainConfig())
    step, best_loss, last_loss = load_training_state(
        checkpoint,
        restored_model,
        config,
        restored_optimizer,
        torch.device("cpu"),
    )

    assert step == 12
    assert best_loss == 2.4
    assert last_loss == 2.5
    assert torch.equal(
        model.token_embeddings.weight.detach(),
        restored_model.token_embeddings.weight.detach(),
    )
    assert random.getstate() == expected_python
    restored_numpy = np.random.get_state()
    assert expected_numpy[0] == restored_numpy[0]
    assert np.array_equal(expected_numpy[1], restored_numpy[1])
    assert torch.equal(expected_torch, torch.get_rng_state())


def test_mixed_precision_is_rejected_on_cpu() -> None:
    from oryu.train import resolve_precision

    with pytest.raises(RuntimeError, match="requires an NVIDIA CUDA device"):
        resolve_precision("bf16", torch.device("cpu"))
