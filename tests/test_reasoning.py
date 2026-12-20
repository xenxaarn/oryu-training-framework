from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from oryu.reasoning.grpo import grpo_clipped_policy_loss, group_relative_advantages
from oryu.reasoning.rewards import exact_answer_reward, extract_final_answer
from oryu.config import ModelConfig
from oryu.model import OryuLM
from oryu.reasoning.sft import _load_base_model, encode_sft_records
from oryu.train import save_checkpoint


class FakeTokenizer:
    """Small deterministic tokenizer stub for testing SFT loss boundaries."""

    _special = {"<pad>": 0, "<bos>": 1, "<eos>": 2}

    def token_to_id(self, token: str) -> int | None:
        return self._special.get(token)

    def get_vocab_size(self) -> int:
        return 64

    def encode(self, text: str) -> SimpleNamespace:
        words = text.split()
        return SimpleNamespace(ids=[3 + (sum(word.encode("utf-8")) % 50) for word in words])


def test_sft_masks_prompt_and_trains_response_and_eos() -> None:
    examples = encode_sft_records(
        [{"prompt": "solve this", "response": "answer 42"}],
        FakeTokenizer(),
        block_size=32,
    )
    example = examples[0]
    prefix_length = len(FakeTokenizer().encode("User:\nsolve this\n\nAssistant:\n").ids)
    assert torch.all(example.labels[:prefix_length] == -100)
    assert example.labels[prefix_length].item() >= 3
    assert example.labels[-1].item() == 2
    assert example.input_ids.numel() == example.labels.numel()


def test_sft_rejects_examples_that_exceed_context() -> None:
    with pytest.raises(ValueError, match="exceeding block_size"):
        encode_sft_records(
            [{"prompt": "many words here", "response": "and more words"}],
            FakeTokenizer(),
            block_size=3,
        )


def test_extract_final_answer_prefers_answer_tag() -> None:
    text = "Work through the problem.\n<answer> 437 </answer>"
    assert extract_final_answer(text) == "437"


def test_exact_answer_reward_handles_text_and_numbers() -> None:
    assert exact_answer_reward("Answer: 437", "437") == 1.0
    assert exact_answer_reward("<answer>4.000000</answer>", "4") == 1.0
    assert exact_answer_reward("Answer: 438", "437") == 0.0


def test_group_relative_advantages_are_centered_per_prompt() -> None:
    rewards = torch.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]])
    advantages = group_relative_advantages(rewards)
    assert torch.allclose(advantages.mean(dim=1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(advantages[1], torch.zeros(3), atol=1e-6)


def test_grpo_clipped_loss_respects_completion_mask() -> None:
    new_log_probs = torch.tensor([[0.1, 0.1], [0.2, 0.2]], requires_grad=True)
    old_log_probs = torch.zeros_like(new_log_probs)
    advantages = torch.tensor([1.0, -1.0])
    completion_mask = torch.tensor([[1, 0], [1, 1]])
    loss = grpo_clipped_policy_loss(
        new_log_probs, old_log_probs, advantages, completion_mask
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert new_log_probs.grad is not None
    assert new_log_probs.grad[0, 1].item() == 0.0


def test_sft_can_load_native_pretraining_checkpoint(tmp_path) -> None:
    config = ModelConfig(
        vocab_size=64,
        block_size=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        multiple_of=16,
    )
    checkpoint = tmp_path / "base"
    save_checkpoint(OryuLM(config), config, checkpoint, step=1, validation_loss=4.2)
    model, loaded_config = _load_base_model(checkpoint, FakeTokenizer(), torch.device("cpu"))
    assert loaded_config.vocab_size == config.vocab_size
    assert model.token_embeddings.weight.shape == (64, 32)


def test_sft_rejects_missing_prompt_or_response() -> None:
    with pytest.raises(ValueError, match="prompt"):
        encode_sft_records([{"prompt": "", "response": "answer"}], FakeTokenizer(), 32)


def test_group_relative_advantages_reject_single_completion() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        group_relative_advantages(torch.tensor([[1.0]]))
