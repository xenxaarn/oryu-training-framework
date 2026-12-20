"""Run a data-free forward/backward/generation smoke test."""

from __future__ import annotations

import torch

from oryu.config import ModelConfig
from oryu.model import OryuLM, count_parameters


def run_smoke_test() -> None:
    torch.manual_seed(7)
    config = ModelConfig(
        vocab_size=128,
        block_size=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        multiple_of=32,
    )
    model = OryuLM(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    targets = torch.randint(0, config.vocab_size, (2, 16))

    logits, loss = model(input_ids, targets)
    if logits.shape != (2, 16, config.vocab_size):
        raise AssertionError(f"Unexpected logits shape: {tuple(logits.shape)}")
    if loss is None or not torch.isfinite(loss):
        raise AssertionError("Loss is missing or non-finite.")
    loss.backward()
    if not any(parameter.grad is not None for parameter in model.parameters()):
        raise AssertionError("No gradients were produced.")

    generated = model.generate(input_ids[:1, :4], max_new_tokens=3, top_k=10)
    if generated.shape != (1, 7):
        raise AssertionError(f"Unexpected generation shape: {tuple(generated.shape)}")

    print("OryuLM smoke test passed.")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Test loss: {loss.item():.4f}")
    print(f"Generated token IDs: {generated[0].tolist()}")


def main() -> None:
    run_smoke_test()


if __name__ == "__main__":
    main()
