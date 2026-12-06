"""Transformer building blocks shared by the text encoder and the decoder."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def lengths_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """[batch] lengths -> [batch, max_len] bool mask, True on real positions."""
    max_len = int(lengths.max()) if max_len is None else max_len
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


class RotaryEmbedding(nn.Module):
    """Rotary position embedding applied to attention queries and keys."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` [batch, heads, time, dim]."""
        t = torch.arange(x.shape[-2], device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)   # keep half precision under autocast (attention needs one dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class AdaLayerNorm(nn.Module):
    """LayerNorm whose scale and shift come from a conditioning vector."""

    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, dim * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class Block(nn.Module):
    """Pre-norm transformer block with rotary attention and adaptive norms."""

    def __init__(self, dim: int, heads: int, cond_dim: int, ff_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = AdaLayerNorm(dim, cond_dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_out = nn.Linear(dim, dim)
        self.norm2 = AdaLayerNorm(dim, cond_dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(dim * ff_mult, dim))
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x, cond)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(
            rope(q), rope(k), v, attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0)
        x = x + self.attn_out(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x, cond))


class Transformer(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, cond_dim: int, ff_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.rope = RotaryEmbedding(dim // heads)
        self.blocks = nn.ModuleList(Block(dim, heads, cond_dim, ff_mult, dropout) for _ in range(depth))

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, cond, mask, self.rope)
        return x


class ConvStack(nn.Module):
    """Residual 1-D convolutions over [batch, time, dim] that respect padding."""

    def __init__(self, dim: int, depth: int, kernel: int = 5, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv1d(dim, dim, kernel, padding=kernel // 2), nn.GELU(), nn.Dropout(dropout))
            for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(depth))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        for conv, norm in zip(self.layers, self.norms):
            x = norm(x + conv((x * m).transpose(1, 2)).transpose(1, 2))
        return x * m


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = 1000 * t[:, None] * freqs[None]
        return self.mlp(torch.cat((args.sin(), args.cos()), dim=-1))
