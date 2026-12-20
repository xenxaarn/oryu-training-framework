"""Self-contained Oryu architecture module copied into Hub exports."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _rope(q: torch.Tensor, k: torch.Tensor, theta: float):
    dim = q.size(-1)
    seq = q.size(-2)
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=q.device, dtype=torch.float32) / dim))
    freq = torch.outer(torch.arange(seq, device=q.device, dtype=torch.float32), inv)
    cos = freq.cos().to(q.dtype)[None, None, :, :]
    sin = freq.sin().to(q.dtype)[None, None, :, :]

    def rotate(x):
        result = torch.empty_like(x)
        result[..., ::2] = x[..., ::2] * cos - x[..., 1::2] * sin
        result[..., 1::2] = x[..., ::2] * sin + x[..., 1::2] * cos
        return result

    return rotate(q), rotate(k)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        value = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return value.to(x.dtype) * self.weight


class _Attention(nn.Module):
    def __init__(self, config):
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

    def forward(self, x):
        batch, seq, width = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _rope(q, k, self.rope_theta)
        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        output = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        output = output.transpose(1, 2).contiguous().view(batch, seq, width)
        return self.resid_dropout(self.o_proj(output))


class _SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = int((8 * config.d_model) / 3)
        hidden = config.multiple_of * math.ceil(hidden / config.multiple_of)
        self.gate_proj = nn.Linear(config.d_model, hidden, bias=False)
        self.up_proj = nn.Linear(config.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class _Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = _RMSNorm(config.d_model, config.norm_eps)
        self.attention = _Attention(config)
        self.ffn_norm = _RMSNorm(config.d_model, config.norm_eps)
        self.feed_forward = _SwiGLU(config)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.ffn_norm(x))


class OryuNativeLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([_Block(config) for _ in range(config.n_layers)])
        self.final_norm = _RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embeddings.weight
        self.apply(self._initialize)
        scale = 0.02 / math.sqrt(2 * config.n_layers)
        for name, parameter in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=scale)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, labels=None):
        if input_ids.ndim != 2 or input_ids.size(1) > self.config.block_size:
            raise ValueError("input_ids must be [batch, sequence] within block_size.")
        x = self.embedding_dropout(self.token_embeddings(input_ids))
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids.")
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        return logits, loss
