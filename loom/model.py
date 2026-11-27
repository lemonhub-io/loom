"""Loom reference model.

One content query is answered by three stores with different jobs:

    local:   causal depthwise conv of width K
    fast:    gated delta matrix. Read S q, then
             S = γ S (I - β k k^T) + β v k^T
    copy:    softmax over the last W tokens, separate softmax over M slots

k and q are unit vectors. The slot bank is written only on a fast miss:

    rel = ||S k - v|| / (||v|| + eps)
    p = sigmoid(4 * (rel - 0.5))

The least-recently written slot takes the binding (k, v). Window tokens and
slots never share a softmax. ``forward`` is a scan of ``step``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loom.config import LoomConfig


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        scale = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * scale * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mult: int):
        super().__init__()
        hidden = mult * d_model
        self.up = nn.Linear(d_model, hidden * 2)
        self.down = nn.Linear(hidden, d_model)

    def forward(self, x: Tensor) -> Tensor:
        activated, gate = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(activated) * gate)


@dataclass
class LayerCache:
    conv: Tensor  # [B, K - 1, D]
    state: Tensor  # [B, H, Dh, Dh], value dim by key dim
    k: Tensor  # [B, W, H, Dh], valid prefix ``length``, oldest first
    v: Tensor  # [B, W, H, Dh]
    length: int
    slots_k: Tensor  # [B, H, M, Dh]
    slots_v: Tensor  # [B, H, M, Dh]
    recency: Tensor  # [B, H, M], 0 means empty


@dataclass
class LoomCache:
    layers: list[LayerCache]
    step: int


class LocalStrand(nn.Module):
    """Causal depthwise conv. Order is the kernel, not a position table."""

    def __init__(self, d_model: int, kernel: int):
        super().__init__()
        if kernel < 1:
            raise ValueError("local_kernel must be >= 1")
        self.kernel = kernel
        self.dw = nn.Conv1d(d_model, d_model, kernel, groups=d_model)
        self.pw = nn.Linear(d_model, d_model)

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return torch.zeros(batch, self.kernel - 1, self.dw.in_channels, device=device, dtype=dtype)

    def step(self, x: Tensor, cache: Tensor) -> tuple[Tensor, Tensor]:
        window = torch.cat([cache, x.unsqueeze(1)], dim=1)
        # Window length is the kernel, so this is one causal output.
        # Call the module: F.conv1d defaults groups to 1 and drops the depthwise grouping.
        y = self.dw(window.transpose(1, 2)).squeeze(-1)
        return self.pw(F.silu(y)), window[:, 1:]


class MemoryStrand(nn.Module):
    """Fast associative matrix, verbatim window, and a slow slot cache.

    The window is the only place a token is scored against another token.
    The matrix stores bindings in constant size and can erase one key.
    A slot is filled only when that matrix cannot already reconstruct v
    from k, and the write goes to the stalest slot.
    """

    promote_alpha = 4.0
    promote_tau = 0.5

    def __init__(self, d_model: int, n_heads: int, window: int, n_slots: int):
        super().__init__()
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if window < 1 or n_slots < 1:
            raise ValueError("window and n_slots must be >= 1")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = window
        self.n_slots = n_slots
        # Keys are unit length, so the usual 1/sqrt(d) scale would flatten softmax.
        self.attn_scale = self.d_head**0.5
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.rates = nn.Linear(d_model, 2 * n_heads)
        self.state_out = nn.Linear(d_model, d_model)
        self.copy_out = nn.Linear(d_model, d_model)
        # Index is distance into the past. 0 is the current token.
        self.rel_bias = nn.Parameter(torch.zeros(window))
        nn.init.zeros_(self.rates.weight)
        nn.init.zeros_(self.state_out.bias)
        with torch.no_grad():
            beta, decay = self.rates.bias.view(2, n_heads)
            beta.fill_(-1.0)
            decay.fill_(-4.0)

    def init_cache(
        self, batch: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dh = self.d_head
        state = torch.zeros(batch, self.n_heads, dh, dh, device=device, dtype=dtype)
        k = torch.zeros(batch, self.window, self.n_heads, dh, device=device, dtype=dtype)
        v = torch.zeros(batch, self.window, self.n_heads, dh, device=device, dtype=dtype)
        slots_k = torch.zeros(batch, self.n_heads, self.n_slots, dh, device=device, dtype=dtype)
        slots_v = torch.zeros(batch, self.n_heads, self.n_slots, dh, device=device, dtype=dtype)
        recency = torch.zeros(batch, self.n_heads, self.n_slots, device=device, dtype=dtype)
        return state, k, v, slots_k, slots_v, recency

    def _append(self, cache: Tensor, token: Tensor, length: int) -> tuple[Tensor, int]:
        token = token.unsqueeze(1)
        if length < self.window:
            cache = torch.cat([cache[:, :length], token, cache[:, length + 1 :]], dim=1)
            return cache, length + 1
        return torch.cat([cache[:, 1:], token], dim=1), length

    def step(
        self,
        x: Tensor,
        state: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        length: int,
        slots_k: Tensor,
        slots_v: Tensor,
        recency: Tensor,
        t: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int, Tensor, Tensor, Tensor]:
        batch = x.shape[0]
        qkv = self.qkv(x).view(batch, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=1)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        raw = self.rates(x).view(batch, 2, self.n_heads)
        beta = torch.sigmoid(raw[:, 0])
        gamma = torch.exp(-F.softplus(raw[:, 1]))

        # Forget, then read. The current binding is written for later tokens.
        state = gamma[:, :, None, None] * state
        fast = torch.einsum("bhij,bhj->bhi", state, q)
        predicted = torch.einsum("bhij,bhj->bhi", state, k)
        miss = (predicted - v).norm(dim=-1) / (v.norm(dim=-1) + 1e-6)
        promote = torch.sigmoid(self.promote_alpha * (miss - self.promote_tau))
        outer = predicted - v
        state = state - beta[:, :, None, None] * outer.unsqueeze(-1) * k.unsqueeze(-2)

        # Same length for keys and values, or a full window shifts them apart.
        k_cache, new_length = self._append(k_cache, k, length)
        v_cache, _ = self._append(v_cache, v, length)
        length = new_length
        window_scores = torch.einsum("bhd,blhd->bhl", q, k_cache[:, :length]) * self.attn_scale
        distances = torch.arange(length - 1, -1, -1, device=x.device)
        window_scores = window_scores + self.rel_bias[distances]
        window_attn = torch.softmax(window_scores, dim=-1)
        copied = torch.einsum("bhl,blhd->bhd", window_attn, v_cache[:, :length])

        # Separate softmax: a slot is an evicted binding, not another token.
        occupied = recency > 0
        slot_scores = torch.einsum("bhd,bhmd->bhm", q, slots_k) * self.attn_scale
        empty = ~occupied.any(dim=-1, keepdim=True)
        slot_scores = slot_scores.masked_fill(~occupied, -1e9)
        slot_scores = torch.where(empty, torch.zeros_like(slot_scores), slot_scores)
        slot_attn = torch.softmax(slot_scores, dim=-1) * (~empty).to(slot_scores.dtype)
        recalled = torch.einsum("bhm,bhmd->bhd", slot_attn, slots_v)

        state_y = self.state_out(fast.reshape(batch, -1))
        copy_y = self.copy_out((copied + recalled).reshape(batch, -1))

        victim = recency.argmin(dim=-1)
        mask = F.one_hot(victim, self.n_slots).to(dtype=x.dtype)
        strength = promote.unsqueeze(-1) * mask
        keep = 1.0 - strength.unsqueeze(-1)
        slots_k = keep * slots_k + strength.unsqueeze(-1) * k.unsqueeze(-2)
        slots_v = keep * slots_v + strength.unsqueeze(-1) * v.unsqueeze(-2)
        slots_k = F.normalize(slots_k, dim=-1)
        touch = strength.detach()
        recency = (1.0 - touch) * recency + touch * float(t)
        return state_y, copy_y, state, k_cache, v_cache, length, slots_k, slots_v, recency


class LoomBlock(nn.Module):
    def __init__(self, config: LoomConfig):
        super().__init__()
        d_model = config.d_model
        self.norm_mix = RMSNorm(d_model)
        self.local = LocalStrand(d_model, config.local_kernel)
        self.memory = MemoryStrand(d_model, config.n_heads, config.window, config.n_slots)
        self.gate = nn.Linear(d_model, 3)
        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, config.ffn_mult)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> LayerCache:
        state, k, v, slots_k, slots_v, recency = self.memory.init_cache(batch, device, dtype)
        return LayerCache(
            conv=self.local.init_cache(batch, device, dtype),
            state=state,
            k=k,
            v=v,
            length=0,
            slots_k=slots_k,
            slots_v=slots_v,
            recency=recency,
        )

    def step(self, x: Tensor, cache: LayerCache, t: int) -> tuple[Tensor, LayerCache]:
        normed = self.norm_mix(x)
        local_y, conv = self.local.step(normed, cache.conv)
        (
            state_y,
            copy_y,
            state,
            k,
            v,
            length,
            slots_k,
            slots_v,
            recency,
        ) = self.memory.step(
            normed,
            cache.state,
            cache.k,
            cache.v,
            cache.length,
            cache.slots_k,
            cache.slots_v,
            cache.recency,
            t,
        )
        gates = torch.sigmoid(self.gate(normed))
        mixed = gates[:, 0:1] * local_y + gates[:, 1:2] * state_y + gates[:, 2:3] * copy_y
        x = x + mixed
        x = x + self.ffn(self.norm_ffn(x))
        updated = LayerCache(conv, state, k, v, length, slots_k, slots_v, recency)
        return x, updated


class Loom(nn.Module):
    def __init__(self, config: LoomConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(LoomBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)

    def init_cache(self, batch: int, device: torch.device | None = None) -> LoomCache:
        device = device or self.embed.weight.device
        dtype = self.embed.weight.dtype
        layers = [layer.init_cache(batch, device, dtype) for layer in self.layers]
        return LoomCache(layers, 0)

    def forward(self, token_ids: Tensor, cache: LoomCache | None = None) -> tuple[Tensor, LoomCache]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, time]")
        batch, time = token_ids.shape
        if cache is None:
            cache = self.init_cache(batch, token_ids.device)
        elif cache.layers[0].state.shape[0] != batch:
            raise ValueError("cache batch does not match token_ids")
        hidden = self.embed(token_ids)
        outputs: list[Tensor] = []
        layers = cache.layers
        for i in range(time):
            x = hidden[:, i]
            updated: list[LayerCache] = []
            t = cache.step + i + 1
            for layer, layer_cache in zip(self.layers, layers):
                x, layer_cache = layer.step(x, layer_cache, t)
                updated.append(layer_cache)
            layers = updated
            outputs.append(x)
        logits = self.head(self.norm(torch.stack(outputs, dim=1)))
        return logits, LoomCache(layers, cache.step + time)
