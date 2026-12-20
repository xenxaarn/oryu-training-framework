"""Decoder-only Transformer using RoPE, RMSNorm, SwiGLU and grouped-query attention."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from oryu.config import ModelConfig


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even = x[..., ::2]
    odd = x[..., 1::2]
    rotated = torch.empty_like(x)
    rotated[..., ::2] = even * cos - odd * sin
    rotated[..., 1::2] = even * sin + odd * cos
    return rotated


def apply_rotary_embedding(
    query: torch.Tensor,
    key: torch.Tensor,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to Q and K tensors shaped [B, H, T, D]."""
    head_dim = query.size(-1)
    sequence_length = query.size(-2)
    device = query.device
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(sequence_length, device=device, dtype=torch.float32)
    frequencies = torch.outer(positions, inv_freq)
    cos = frequencies.cos().to(dtype=query.dtype)[None, None, :, :]
    sin = frequencies.sin().to(dtype=query.dtype)[None, None, :, :]
    return _rotate_pairs(query, cos, sin), _rotate_pairs(key, cos, sin)


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype=x.dtype) * self.weight


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.rope_theta = config.rope_theta

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, dimension = x.shape
        query = self.q_proj(x).view(
            batch_size, sequence_length, self.n_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k_proj(x).view(
            batch_size, sequence_length, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v_proj(x).view(
            batch_size, sequence_length, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        query, key = apply_rotary_embedding(query, key, self.rope_theta)
        if self.n_kv_heads != self.n_heads:
            repeat_factor = self.n_heads // self.n_kv_heads
            key = key.repeat_interleave(repeat_factor, dim=1)
            value = value.repeat_interleave(repeat_factor, dim=1)

        attention_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, dimension
        )
        return self.resid_dropout(self.o_proj(attention_output))


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dimension = int((8 * config.d_model) / 3)
        hidden_dimension = config.multiple_of * math.ceil(hidden_dimension / config.multiple_of)
        self.gate_proj = nn.Linear(config.d_model, hidden_dimension, bias=False)
        self.up_proj = nn.Linear(config.d_model, hidden_dimension, bias=False)
        self.down_proj = nn.Linear(hidden_dimension, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class OryuLM(nn.Module):
    """A causal language model initialized from random weights."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embeddings.weight
        self.apply(self._initialize_weights)
        self._scale_residual_projections()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        scale = 0.02 / math.sqrt(2 * self.config.n_layers)
        for name, parameter in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")
        if input_ids.size(1) > self.config.block_size:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds block_size "
                f"{self.config.block_size}."
            )
        x = self.embedding_dropout(self.token_embeddings(input_ids))
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids.")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 50,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence].")
        if temperature < 0:
            raise ValueError("temperature cannot be negative; use 0 for greedy decoding.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive or None.")
        if eos_token_id is not None and not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError("eos_token_id must be within the model vocabulary.")
        was_training = self.training
        self.eval()
        try:
            finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.config.block_size :]
                logits, _ = self(context)
                next_token_logits = logits[:, -1, :]
                if temperature == 0:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                else:
                    next_token_logits = next_token_logits / temperature
                    if top_k is not None:
                        k = min(top_k, next_token_logits.size(-1))
                        values, _ = torch.topk(next_token_logits, k)
                        threshold = values[:, [-1]]
                        next_token_logits = next_token_logits.masked_fill(
                            next_token_logits < threshold, float("-inf")
                        )
                    probabilities = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1)
                if eos_token_id is not None:
                    next_token = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(next_token, eos_token_id),
                        next_token,
                    )
                    finished |= next_token.squeeze(1).eq(eos_token_id)
                input_ids = torch.cat((input_ids, next_token), dim=1)
                if eos_token_id is not None and bool(finished.all()):
                    break
        finally:
            self.train(was_training)
        return input_ids


def count_parameters(model: nn.Module) -> int:
    """Count unique trainable parameters (tied weights are counted once)."""
    seen: set[int] = set()
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad and id(parameter) not in seen:
            seen.add(id(parameter))
            total += parameter.numel()
    return total
