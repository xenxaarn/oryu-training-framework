"""Tensor primitives used by the Oryu single-device GRPO trainer.

This module contains the policy-loss and group-advantage calculations. The
rollout, reward, optimization and checkpoint workflow lives in grpo_train.py.
"""

from __future__ import annotations

import torch


def group_relative_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize rewards within each prompt's sampled completion group.

    Args:
        rewards: Float tensor shaped ``[num_prompts, completions_per_prompt]``.
        eps: Numerical stability constant.

    Returns:
        Advantages with the same shape, centered and scaled within each group.
    """
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("rewards must have shape [num_prompts, at least 2 completions].")
    if eps <= 0:
        raise ValueError("eps must be positive.")
    rewards = rewards.float()
    means = rewards.mean(dim=1, keepdim=True)
    stds = rewards.std(dim=1, keepdim=True, unbiased=False)
    return (rewards - means) / stds.clamp_min(eps)


def grpo_clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_range: float = 0.2,
) -> torch.Tensor:
    """Compute a masked PPO-style clipped surrogate loss for GRPO updates.

    Log-probability and mask tensors are shaped ``[batch, completion_tokens]``;
    advantages are shaped ``[batch]``. Caller is responsible for obtaining
    completion-only log probabilities and stopping gradients through old policy.
    """
    if new_log_probs.shape != old_log_probs.shape or new_log_probs.shape != completion_mask.shape:
        raise ValueError("log-probability and completion-mask tensors must have identical shapes.")
    if new_log_probs.ndim != 2 or advantages.shape != (new_log_probs.size(0),):
        raise ValueError("Expected log_probs [batch, tokens] and advantages [batch].")
    if not 0.0 < clip_range < 1.0:
        raise ValueError("clip_range must be between 0 and 1.")

    ratio = torch.exp(new_log_probs - old_log_probs)
    expanded_advantages = advantages.to(new_log_probs.dtype).unsqueeze(-1)
    unclipped = ratio * expanded_advantages
    clipped = ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * expanded_advantages
    token_loss = -torch.minimum(unclipped, clipped)
    mask = completion_mask.to(dtype=token_loss.dtype)
    denominator = mask.sum().clamp_min(1.0)
    return (token_loss * mask).sum() / denominator
