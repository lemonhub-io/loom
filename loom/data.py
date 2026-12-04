"""Episode batches from the synthetic key-value shards.

Each row is one episode, right-padded with id 0. Padding is only on the
right, so it cannot change the logits inside the episode.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

import torch

from loom.synth import BIND, RECALL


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
        out_tokens[row, :n].copy_(tokens[start:end])
        out_loss[row, :n].copy_(loss[start:end])
    return out_tokens, out_loss, lengths


def _alternate_query(
    tokens: list[int], supervise: list[bool], rng: random.Random
) -> tuple[int, int, int] | None:
    bound: dict[int, int] = {}
    revealed: set[int] = set()
    choices: list[tuple[int, list[tuple[int, int]]]] = []
    latest = None
    for i, token in enumerate(tokens):
        if token == BIND:
            latest, value = tokens[i + 1 : i + 3]
            bound[latest] = value
            revealed.discard(latest)
        elif token == RECALL:
            key, value = tokens[i + 1 : i + 3]
            if supervise[i + 2] and key != latest and key not in revealed:
                alternatives = [
                    (other, target) for other, target in bound.items()
                    if other != latest and other not in revealed and target != value
                ]
                if alternatives:
                    choices.append((i + 2, alternatives))
            # A value in the prefix remains a clue even if its own loss was masked.
            revealed.add(key)
    if not choices:
        return None
    answer, alternatives = rng.choice(choices)
    key, target = rng.choice(alternatives)
    return answer, key, target


def append_key_contrasts(
    tokens: torch.Tensor, supervise: torch.Tensor, rng: random.Random
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Append matched query prefixes and index their original supervised answers."""
    batch, width = tokens.shape
    rows = list(range(batch))
    rng.shuffle(rows)
    label_counts = supervise.sum(dim=1)
    offsets = label_counts.cumsum(0) - label_counts
    pairs, anchors = [], []
    for row in rows:
        alternate = _alternate_query(tokens[row].tolist(), supervise[row].tolist(), rng)
        if alternate is None:
            continue
        answer, key, value = alternate
        pairs.append((row, answer, key, value))
        anchors.append(int(offsets[row]) + int(supervise[row, :answer].sum()))
        if len(pairs) >= max(1, batch // 4):
            break
    if not pairs:
        return tokens, supervise, None

    extra = tokens.new_zeros((len(pairs), width))
    labels = supervise.new_zeros((len(pairs), width))
    for index, (row, answer, key, value) in enumerate(pairs):
        extra[index, :answer - 1] = tokens[row, :answer - 1]
        extra[index, answer - 1] = key
        extra[index, answer] = value
        labels[index, answer] = True
    return torch.cat((tokens, extra)), torch.cat((supervise, labels)), torch.tensor(anchors)


def iter_batches(
    root: Path, split: str, batch_episodes: int, seed: int, *,
    before_shard: Callable[[Path], None] | None = None,
):
    meta = load_meta(root)
    names = list(meta[split]["shards"])
    rng = random.Random(seed)
    rng.shuffle(names)
    for name in names:
        path = root / name
        if before_shard is not None:
            before_shard(path)
        tokens, loss, offsets = open_shard(path)
        n = int(offsets.numel()) - 1
        order = list(range(n))
        rng.shuffle(order)
        lengths = (offsets[1:] - offsets[:-1]).tolist()
        buckets: dict[int, list[int]] = {}
        for index in order:
            buckets.setdefault(lengths[index] // 16, []).append(index)
        groups: list[list[int]] = []
        for indices in buckets.values():
            for start in range(0, len(indices), batch_episodes):
                groups.append(indices[start : start + batch_episodes])
        rng.shuffle(groups)
        for indices in groups:
            yield collate(tokens, loss, offsets, indices)
