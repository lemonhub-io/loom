"""Episode batches from the synthetic key-value shards.

Each row is one episode, right-padded with id 0. Padding is only on the
right, so it cannot change the logits inside the episode.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

def load_meta(root: Path) -> dict:
    path = root / "meta.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run python -m loom.synth")
    meta = json.loads(path.read_text())
    if meta.get("version") != 1:
        raise SystemExit(f"unsupported data version in {path}")
    return meta


def open_shard(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shard = torch.load(path, weights_only=True)
    tokens, loss, offsets = shard["tokens"], shard["loss"], shard["offsets"]
    if (
        tokens.shape != loss.shape
        or int(offsets[0]) != 0
        or int(offsets[-1]) != int(tokens.numel())
    ):
        raise RuntimeError(f"bad shard {path}")
    return tokens, loss, offsets


def collate(
    tokens: torch.Tensor,
    loss: torch.Tensor,
    offsets: torch.Tensor,
    indices: list[int],
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    spans = [(int(offsets[i]), int(offsets[i + 1])) for i in indices]
    lengths = [end - start for start, end in spans]
    width = max(lengths)
    rows = len(spans)
    out_tokens = torch.zeros(rows, width, dtype=torch.long)
    out_loss = torch.zeros(rows, width, dtype=torch.bool)
    for row, (start, end) in enumerate(spans):
        n = end - start
        out_tokens[row, :n] = tokens[start:end].to(torch.long)
        out_loss[row, :n] = loss[start:end].to(torch.bool)
    return out_tokens, out_loss, lengths


def iter_batches(root: Path, split: str, batch_episodes: int, seed: int):
    meta = load_meta(root)
    names = list(meta[split]["shards"])
    rng = random.Random(seed)
    rng.shuffle(names)
    for name in names:
        tokens, loss, offsets = open_shard(root / name)
        n = int(offsets.numel()) - 1
        order = list(range(n))
        rng.shuffle(order)
        buckets: dict[int, list[int]] = {}
        for index in order:
            length = int(offsets[index + 1] - offsets[index])
            buckets.setdefault(length // 16, []).append(index)
        groups: list[list[int]] = []
        for indices in buckets.values():
            for start in range(0, len(indices), batch_episodes):
                groups.append(indices[start : start + batch_episodes])
        rng.shuffle(groups)
        for indices in groups:
            yield collate(tokens, loss, offsets, indices)
