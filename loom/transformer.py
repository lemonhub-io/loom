"""Causal full-attention control for synthetic recall."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loom.model import RMSNorm, SwiGLU


@dataclass
class TransformerConfig:
    vocab_size: int = 256
    d_model: int = 160
    n_layers: int = 5
    n_heads: int = 5
    ffn_hidden: int = 592


def preset_config(name: str | None) -> TransformerConfig:
    """Match a Loom preset's depth, width, and head count.

    ``None`` and ``2m`` are the existing control. ``8m`` uses SwiGLU width
    948, the integer closest to that Loom preset's 8,016,536 parameters.
    """
    if name is None or name == "2m":
        return TransformerConfig()
    if name == "8m":
        return TransformerConfig(d_model=256, n_layers=8, n_heads=8, ffn_hidden=948)
    raise ValueError(f"unknown transformer preset {name}")


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        dim = config.d_model
        self.heads = config.n_heads
        self.norm_attn = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm_ffn = RMSNorm(dim)
        self.ffn = SwiGLU(dim, config.ffn_hidden)

    @staticmethod
    def _rotate(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
        first, second = x.float().chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1).to(x.dtype)

    def forward(self, x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
        batch, time, dim = x.shape
        qkv = self.qkv(self.norm_attn(x)).view(batch, time, 3, self.heads, dim // self.heads)
        q, k, v = (part.transpose(1, 2) for part in qkv.unbind(dim=2))
        q, k = self._rotate(q, sin, cos), self._rotate(k, sin, cos)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, time, dim))
        return x + self.ffn(self.norm_ffn(x))


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        if config.n_heads < 1 or config.d_model % (2 * config.n_heads) != 0:
            raise ValueError("Transformer needs an even head dimension")
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(
        self, token_ids: Tensor, *, logit_positions: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, None]:
        head_dim = self.config.d_model // self.config.n_heads
        position = torch.arange(token_ids.size(1), device=token_ids.device, dtype=torch.float32)
        frequency = 10000 ** (-torch.arange(0, head_dim, 2, device=token_ids.device, dtype=torch.float32) / head_dim)
        phase = position[:, None] * frequency
        sin, cos = phase.sin(), phase.cos()
        x = self.embed(token_ids)
        for layer in self.layers:
            x = layer(x, sin, cos)
        if logit_positions is not None:
            x = x[logit_positions]
        return self.head(self.norm(x)), None
