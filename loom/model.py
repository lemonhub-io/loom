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
slots never share a softmax. Projections, convolution, the window, and the
FFN run on the whole chunk. The matrix and the slots stay a token-order scan
so a later chunk matches one full pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loom.config import LoomConfig


_LOW_PRECISION = (torch.float16, torch.bfloat16)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        if x.is_cuda and x.dtype in _LOW_PRECISION:
            fp32 = x.float()
            scale = fp32.square().mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            return (fp32 * scale).to(x.dtype) * self.weight
        scale = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * scale * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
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

    def chunk(
        self, x: Tensor, cache: Tensor, positions: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        # ``cache`` is the previous K-1 normalized inputs, so the left edge
        # matches stepping one token at a time. Grouped conv lives on the module.
        seq = torch.cat([cache, x], dim=1)
        y = self.dw(seq.transpose(1, 2)).transpose(1, 2)
        keep = self.kernel - 1
        new_cache = seq[:, -keep:].clone() if keep else cache
        if positions is not None:
            y = y[positions]
        return self.pw(F.silu(y)), new_cache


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
        scan_dtype = torch.float32 if device.type == "cuda" and dtype in _LOW_PRECISION else dtype
        state = torch.zeros(batch, self.n_heads, dh, dh, device=device, dtype=scan_dtype)
        k = torch.zeros(batch, self.window, self.n_heads, dh, device=device, dtype=dtype)
        v = torch.zeros(batch, self.window, self.n_heads, dh, device=device, dtype=dtype)
        slots_k = torch.zeros(batch, self.n_heads, self.n_slots, dh, device=device, dtype=scan_dtype)
        slots_v = torch.zeros(batch, self.n_heads, self.n_slots, dh, device=device, dtype=scan_dtype)
        recency = torch.zeros(batch, self.n_heads, self.n_slots, device=device, dtype=scan_dtype)
        return state, k, v, slots_k, slots_v, recency

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch, time, _ = x.shape
        qkv = self.qkv(x).view(batch, time, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        raw = self.rates(x).view(batch, time, 2, self.n_heads)
        if q.is_cuda and q.dtype in _LOW_PRECISION:
            q = F.normalize(q.float(), dim=-1).to(q.dtype)
            k = F.normalize(k.float(), dim=-1).to(k.dtype)
            raw = raw.float()
        else:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
        beta = torch.sigmoid(raw[:, :, 0])
        gamma = torch.exp(-F.softplus(raw[:, :, 1]))
        return q, k, v, beta, gamma

    def window_chunk(
        self, q: Tensor, k: Tensor, v: Tensor, k_cache: Tensor, v_cache: Tensor, length: int,
        positions: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, int]:
        """Read up to W queries with one shared K/V block of at most 2W - 1 tokens."""
        batch, time, heads, dim = q.shape
        width = self.window
        blocks = (time + width - 1) // width
        block = (time + blocks - 1) // blocks
        prefix = min(length, width - 1)
        keys = torch.cat([k_cache[:, length - prefix : length], k], dim=1)
        values = torch.cat([v_cache[:, length - prefix : length], v], dim=1)
        count = prefix + time
        if count > width:
            # The returned cache owns its storage even for a single-stream prefill.
            new_k = keys[:, -width:].clone(memory_format=torch.contiguous_format)
            new_v = values[:, -width:].clone(memory_format=torch.contiguous_format)
        elif count < width:
            pad = (0, 0, 0, 0, 0, width - count)
            new_k, new_v = F.pad(keys, pad), F.pad(values, pad)
        else:
            new_k, new_v = keys, values

        if q.is_cuda and q.dtype in _LOW_PRECISION:
            # Keep the working windows in the projection dtype before unfolding.
            keys, values = keys.to(q.dtype), values.to(q.dtype)
        if positions is not None and positions[0].numel() * min(width, count) <= batch * time:
            copied = self._selected_window(q, keys, values, prefix, positions)
            return copied, new_k, new_v, min(count, width)

        history = prefix if time <= width else width - 1
        left = history - prefix
        right = blocks * block - time
        span = history + block
        if left or right:
            pad = (0, 0, 0, 0, left, right)
            keys, values = F.pad(keys, pad), F.pad(values, pad)
        if right:
            q = F.pad(q, (0, 0, 0, 0, 0, right))

        # [B, blocks, H, queries or keys, Dh]
        queries = q.reshape(batch, blocks, block, heads, dim).transpose(2, 3)
        key_blocks = keys.unfold(1, span, block).movedim(-1, 3)
        value_blocks = values.unfold(1, span, block).movedim(-1, 3)
        scores = (queries @ key_blocks.transpose(-1, -2)) * self.attn_scale
        columns = torch.arange(span, device=q.device)
        distances = history + torch.arange(block, device=q.device)[:, None] - columns
        invalid = (distances < 0) | (distances >= width)
        bias = self.rel_bias[distances.clamp(0, width - 1)]
        scores = (scores + bias).masked_fill(invalid, float("-inf"))
        if left:
            starts = torch.arange(blocks, device=q.device) * block
            missing = starts[:, None] + columns < left
            scores = scores.masked_fill(missing[None, :, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        copied = (weights @ value_blocks).transpose(2, 3).reshape(batch, time + right, heads, dim)
        copied = copied[:, :time]
        if positions is not None:
            copied = copied[positions]
        return copied, new_k, new_v, min(count, width)

    def _selected_window(
        self, q: Tensor, keys: Tensor, values: Tensor, prefix: int,
        positions: tuple[Tensor, Tensor],
    ) -> Tensor:
        query = q[positions]
        rows, times = positions
        width = min(self.window, keys.shape[1])
        distances = torch.arange(width - 1, -1, -1, device=q.device)
        columns = prefix + times.remainder(q.shape[1]).unsqueeze(-1) - distances
        lookup = (rows.unsqueeze(-1), columns.clamp_min(0))
        selected_keys = keys[lookup].transpose(-3, -2)
        selected_values = values[lookup].transpose(-3, -2)
        scores = (query.unsqueeze(-2) @ selected_keys.transpose(-2, -1)).squeeze(-2) * self.attn_scale
        scores = (scores + self.rel_bias[distances]).masked_fill(columns.unsqueeze(-2) < 0, float("-inf"))
        return (torch.softmax(scores, dim=-1).unsqueeze(-2) @ selected_values).squeeze(-2)

    def scan(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        beta: Tensor,
        gamma: Tensor,
        state: Tensor,
        slots_k: Tensor,
        slots_v: Tensor,
        recency: Tensor,
        step0: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Token order. Read the decayed matrix before writing the new binding."""
        args = (q, k, v, beta, gamma, state, slots_k, slots_v, recency)
        if q.is_cuda and q.dtype in _LOW_PRECISION:
            with torch.autocast(device_type="cuda", enabled=False):
                fast, recalled, state, slots_k, slots_v, recency = self._run_scan(
                    *(tensor.float() for tensor in args), step0
                )
            return fast.to(q.dtype), recalled.to(q.dtype), state, slots_k, slots_v, recency
        return self._run_scan(*args, step0)

    def _run_scan(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        beta: Tensor,
        gamma: Tensor,
        state: Tensor,
        slots_k: Tensor,
        slots_v: Tensor,
        recency: Tensor,
        step0: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        from loom.scan import fused_scan

        fused = fused_scan(
            q, k, v, beta, gamma, state, slots_k, slots_v, recency,
            step0, self.promote_alpha, self.promote_tau, float(self.attn_scale),
        )
        if fused is not None:
            return fused
        return self._scan_eager(q, k, v, beta, gamma, state, slots_k, slots_v, recency, step0)

    def _scan_eager(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        beta: Tensor,
        gamma: Tensor,
        state: Tensor,
        slots_k: Tensor,
        slots_v: Tensor,
        recency: Tensor,
        step0: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        fast_steps: list[Tensor] = []
        slot_steps: list[Tensor] = []
        for i in range(q.shape[1]):
            query, key, value = q[:, i], k[:, i], v[:, i]
            state = gamma[:, i, :, None, None] * state
            both = torch.matmul(state, torch.stack([query, key], dim=-1))
            fast, predicted = both.unbind(dim=-1)
            miss = (predicted - value).norm(dim=-1) / (value.norm(dim=-1) + 1e-6)
            promote = torch.sigmoid(self.promote_alpha * (miss - self.promote_tau))
            error = predicted - value
            state = state - beta[:, i, :, None, None] * error.unsqueeze(-1) * key.unsqueeze(-2)

            occupied = recency > 0
            slot_scores = torch.einsum("bhd,bhmd->bhm", query, slots_k) * self.attn_scale
            empty = ~occupied.any(dim=-1, keepdim=True)
            slot_scores = slot_scores.masked_fill(~occupied, -1e9)
            slot_scores = torch.where(empty, torch.zeros_like(slot_scores), slot_scores)
            slot_attn = torch.softmax(slot_scores, dim=-1) * (~empty).to(slot_scores.dtype)
            fast_steps.append(fast)
            slot_steps.append(torch.einsum("bhm,bhmd->bhd", slot_attn, slots_v))

            victim = recency.argmin(dim=-1)
            mask = F.one_hot(victim, self.n_slots).to(dtype=q.dtype)
            strength = promote.unsqueeze(-1) * mask
            keep = 1.0 - strength.unsqueeze(-1)
            slots_k = keep * slots_k + strength.unsqueeze(-1) * key.unsqueeze(-2)
            slots_v = keep * slots_v + strength.unsqueeze(-1) * value.unsqueeze(-2)
            # An empty slot is exactly 0. Normalizing that vector backprops ~1/eps.
            alive = slots_k.detach().square().sum(dim=-1, keepdim=True) > 0
            slots_k = torch.where(alive, F.normalize(slots_k, dim=-1), slots_k)
            touch = strength.detach()
            recency = (1.0 - touch) * recency + touch * float(step0 + i + 1)
        return torch.stack(fast_steps, dim=1), torch.stack(slot_steps, dim=1), state, slots_k, slots_v, recency


class LoomBlock(nn.Module):
    def __init__(self, config: LoomConfig):
        super().__init__()
        d_model = config.d_model
        self.norm_mix = RMSNorm(d_model)
        self.local = LocalStrand(d_model, config.local_kernel)
        self.memory = MemoryStrand(d_model, config.n_heads, config.window, config.n_slots)
        self.gate = nn.Linear(d_model, 3)
        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_model * config.ffn_mult)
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

    def chunk(
        self, x: Tensor, cache: LayerCache, step0: int,
        positions: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, LayerCache]:
        normed = self.norm_mix(x)
        local_y, conv = self.local.chunk(normed, cache.conv, positions)
        q, k, v, beta, gamma = self.memory.project(normed)
        copied, k_cache, v_cache, length = self.memory.window_chunk(
            q, k, v, cache.k, cache.v, cache.length, positions
        )
        fast, recalled, state, slots_k, slots_v, recency = self.memory.scan(
            q, k, v, beta, gamma, cache.state, cache.slots_k, cache.slots_v, cache.recency, step0
        )
        if positions is not None:
            x, normed = x[positions], normed[positions]
            fast, recalled = fast[positions], recalled[positions]
        state_y = self.memory.state_out(fast.flatten(-2))
        copy_y = self.memory.copy_out((copied + recalled).flatten(-2))
        gates = torch.sigmoid(self.gate(normed))
        mixed = gates[..., 0:1] * local_y + gates[..., 1:2] * state_y + gates[..., 2:3] * copy_y
        y = x + mixed
        y = y + self.ffn(self.norm_ffn(y))
        updated = LayerCache(conv, state, k_cache, v_cache, length, slots_k, slots_v, recency)
        return y, updated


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
        device = torch.device(device) if device is not None else self.embed.weight.device
        dtype = self.embed.weight.dtype
        layers = [layer.init_cache(batch, device, dtype) for layer in self.layers]
        return LoomCache(layers, 0)

    def forward(
        self,
        token_ids: Tensor,
        cache: LoomCache | None = None,
        *,
        logit_positions: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, LoomCache]:
        """Return full logits, or [N, vocab] for requested (batch, time) indices."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, time]")
        batch, time = token_ids.shape
        if cache is None:
            cache = self.init_cache(batch, token_ids.device)
        elif cache.layers[0].state.shape[0] != batch:
            raise ValueError("cache batch does not match token_ids")
        hidden = self.embed(token_ids)
        layers: list[LayerCache] = []
        selected = None
        if logit_positions is not None and all(
            index.dtype in (torch.int32, torch.int64) for index in logit_positions
        ):
            rows, times = logit_positions
            selected = torch.broadcast_tensors(rows.to(hidden.device), times.to(hidden.device))
        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache.layers)):
            positions = selected if index == len(self.layers) - 1 else None
            hidden, layer_cache = layer.chunk(hidden, layer_cache, cache.step, positions)
            layers.append(layer_cache)
        if logit_positions is not None and (selected is None or not self.layers):
            hidden = hidden[logit_positions]
        logits = self.head(self.norm(hidden))
        return logits, LoomCache(layers, cache.step + time)
