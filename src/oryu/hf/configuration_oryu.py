"""Hugging Face configuration for the Oryu decoder-only language model."""

from __future__ import annotations

from transformers import PretrainedConfig


class OryuConfig(PretrainedConfig):
    model_type = "oryu"

    def __init__(
        self,
        vocab_size: int = 32000,
        block_size: int = 2048,
        d_model: int = 1024,
        n_layers: int = 24,
        n_heads: int = 16,
        n_kv_heads: int = 4,
        multiple_of: int = 256,
        dropout: float = 0.0,
        norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        **kwargs,
    ) -> None:
        kwargs.setdefault("tie_word_embeddings", True)
        kwargs.setdefault("use_cache", False)
        super().__init__(**kwargs)
        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)
        self.max_position_embeddings = self.block_size
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.multiple_of = int(multiple_of)
        self.dropout = float(dropout)
        self.norm_eps = float(norm_eps)
        self.rope_theta = float(rope_theta)
        self.validate()

    def validate(self) -> None:
        if self.vocab_size < 4 or self.block_size < 2:
            raise ValueError("vocab_size must be >= 4 and block_size must be >= 2.")
        if self.d_model <= 0 or self.n_layers <= 0 or self.multiple_of <= 0:
            raise ValueError("Model dimensions must be positive.")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("Attention head counts must be positive.")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("d_model/n_heads and n_heads/n_kv_heads must divide evenly.")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("Attention head dimension must be even for RoPE.")
        if not 0.0 <= self.dropout < 1.0 or self.norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("Invalid dropout, norm_eps or rope_theta value.")
