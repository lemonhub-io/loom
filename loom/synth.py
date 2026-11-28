"""Synthetic key-value episodes for Loom.

Each episode is a stream of binds and recalls. Keys and values use disjoint
ids, so a token's role is not a guess. A recall's label is the latest value
bound to that key. Loss is 1 only on that answer token.

Four episode shapes, mixed so the label is not a positional trick:

- stream: binds and recalls interleaved. Queries prefer older keys.
- overwrite: some keys are bound twice. The label is the second value.
- delay: a filler gap longer than the default window, then a query whose
  bind sits before the gap. A couple of new binds may sit inside the window.
- interference: consecutive key ids, independent values.

The training split has exactly ``--pairs`` supervised recalls (default 2_000_000).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

PAD = 0
BOS = 1
BIND = 2
RECALL = 3
KEY_LO, KEY_HI = 5, 125
VAL_LO, VAL_HI = 125, 245
FILL_LO, FILL_HI = 245, 255

_BUILDERS = ("stream", "overwrite", "delay", "interference")
_WEIGHTS = (55, 20, 15, 10)


class _Episode:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.tokens = [BOS]
        self.loss = [0]
        self.current: dict[int, int] = {}
        self.order: list[int] = []

    def bind(self, key: int) -> None:
        value = self.rng.randrange(VAL_LO, VAL_HI)
        if key in self.current:
            self.order.remove(key)
        self.order.append(key)
        self.current[key] = value
        self.tokens.extend((BIND, key, value))
        self.loss.extend((0, 0, 0))

    def recall(self, key: int) -> None:
        self.tokens.extend((RECALL, key, self.current[key]))
        self.loss.extend((0, 0, 1))

    def gap(self, length: int) -> None:
        for _ in range(length):
            self.tokens.append(self.rng.randrange(FILL_LO, FILL_HI))
            self.loss.append(0)

    def pick(self, how: str) -> int:
        count = len(self.order)
        if how == "old":
            return self.order[self.rng.randrange(0, max(1, count // 2))]
        if how == "recent":
            return self.order[self.rng.randrange(max(0, count - 3), count)]
        if how == "not_last" and count > 1:
            return self.order[self.rng.randrange(0, count - 1)]
        return self.order[self.rng.randrange(count)]


def _stream(rng: random.Random) -> _Episode:
    episode = _Episode(rng)
    keys = rng.sample(range(KEY_LO, KEY_HI), rng.randint(10, 28))
    for key in keys[:4]:
        episode.bind(key)
    rest: list[tuple[str, int | None]] = [("b", key) for key in keys[4:]]
    rest += [("r", None)] * rng.randint(4, 10)
    rng.shuffle(rest)
    for kind, key in rest:
        if kind == "b":
            episode.bind(key)
        else:
            how = rng.choices(("old", "recent", "any", "not_last"), weights=(3, 2, 2, 3))[0]
            episode.recall(episode.pick(how))
    return episode


def _overwrite(rng: random.Random) -> _Episode:
    episode = _Episode(rng)
    keys = rng.sample(range(KEY_LO, KEY_HI), rng.randint(8, 20))
    for key in keys:
        episode.bind(key)
    rebound = rng.sample(keys, rng.randint(2, max(2, len(keys) // 3)))
    for key in rebound:
        episode.bind(key)
    for _ in range(rng.randint(4, 10)):
        if rng.random() < 0.6:
            episode.recall(rng.choice(rebound))
        else:
            episode.recall(episode.pick("old"))
    return episode


def _delay(rng: random.Random) -> _Episode:
    episode = _Episode(rng)
    keys = rng.sample(range(KEY_LO, KEY_HI), rng.randint(8, 16))
    for key in keys:
        episode.bind(key)
    episode.gap(rng.randint(48, 96))
    spare = [key for key in range(KEY_LO, KEY_HI) if key not in episode.current]
    for key in rng.sample(spare, rng.randint(0, 2)):
        episode.bind(key)
    for _ in range(rng.randint(4, 8)):
        episode.recall(rng.choice(keys))
    return episode


def _interference(rng: random.Random) -> _Episode:
    episode = _Episode(rng)
    start = rng.randrange(KEY_LO, KEY_HI - 16)
    keys = list(range(start, start + 16))
    rng.shuffle(keys)
    for key in keys:
        episode.bind(key)
    for _ in range(rng.randint(4, 8)):
        episode.recall(episode.pick("not_last"))
    return episode


_KIND = {
    "stream": _stream,
    "overwrite": _overwrite,
    "delay": _delay,
    "interference": _interference,
}


def check(tokens: list[int], loss: list[int]) -> int:
    if len(tokens) != len(loss) or not tokens or tokens[0] != BOS or loss[0] != 0:
        raise RuntimeError("bad frame")
    bound: dict[int, int] = {}
    index = 1
    recalls = 0
    while index < len(tokens):
        op = tokens[index]
        if op == BIND or op == RECALL:
            if index + 2 >= len(tokens):
                raise RuntimeError("truncated op")
            key, value = tokens[index + 1], tokens[index + 2]
            if not (KEY_LO <= key < KEY_HI and VAL_LO <= value < VAL_HI):
                raise RuntimeError("role mixup")
            if op == BIND:
                if loss[index] or loss[index + 1] or loss[index + 2]:
                    raise RuntimeError("bind is supervised")
                bound[key] = value
            else:
                if loss[index] or loss[index + 1] or loss[index + 2] != 1:
                    raise RuntimeError("recall loss")
                if bound.get(key) != value:
                    raise RuntimeError("stale value")
                recalls += 1
            index += 3
        elif FILL_LO <= op < FILL_HI:
            if loss[index]:
                raise RuntimeError("filler is supervised")
            index += 1
        else:
            raise RuntimeError(f"bad token {op}")
    if recalls < 1:
        raise RuntimeError("no recall")
    return recalls


def _trim(tokens: list[int], loss: list[int], need: int) -> tuple[list[int], list[int]]:
    seen = 0
    for index, bit in enumerate(loss):
        if bit:
            seen += 1
            if seen == need:
                return tokens[: index + 1], loss[: index + 1]
    raise RuntimeError("episode has too few recalls")


def _pack(episodes: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
    tokens = [token for episode, _ in episodes for token in episode]
    loss = [bit for _, episode_loss in episodes for bit in episode_loss]
    offsets = [0]
    for episode, _ in episodes:
        offsets.append(offsets[-1] + len(episode))
    return {
        "tokens": torch.tensor(tokens, dtype=torch.uint8),
        "loss": torch.tensor(loss, dtype=torch.uint8),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
    }


def _write_split(out: Path, split: str, n_pairs: int, seed: int, shard_episodes: int) -> dict[str, int | list[str]]:
    rng = random.Random(seed)
    builders = [_KIND[name] for name in _BUILDERS]
    pending: list[tuple[list[int], list[int]]] = []
    names: list[str] = []
    got = 0
    episodes = 0
    tokens = 0
    shard_id = 0

    def flush() -> None:
        nonlocal shard_id, pending
        if not pending:
            return
        name = f"{split}-{shard_id:04d}.pt"
        torch.save(_pack(pending), out / name)
        names.append(name)
        shard_id += 1
        pending = []

    while got < n_pairs:
        episode = rng.choices(builders, weights=_WEIGHTS, k=1)[0](rng)
        token_row, loss_row = episode.tokens, episode.loss
        have = check(token_row, loss_row)
        if got + have > n_pairs:
            token_row, loss_row = _trim(token_row, loss_row, n_pairs - got)
            have = check(token_row, loss_row)
        pending.append((token_row, loss_row))
        got += have
        episodes += 1
        tokens += len(token_row)
        if len(pending) >= shard_episodes:
            flush()
    flush()
    saved = 0
    for name in names:
        shard = torch.load(out / name, weights_only=True)
        saved += int(shard["loss"].sum().item())
        first = int(shard["offsets"][1])
        check(shard["tokens"][:first].tolist(), shard["loss"][:first].tolist())
    if saved != n_pairs:
        raise RuntimeError(f"{split} saved {saved} pairs, wanted {n_pairs}")
    return {"pairs": got, "episodes": episodes, "tokens": tokens, "shards": names}


def synthesize(out: Path, pairs: int, seed: int, val_pairs: int, shard_episodes: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    train = _write_split(out, "train", pairs, seed, shard_episodes)
    val = _write_split(out, "val", val_pairs, seed + 1, shard_episodes)
    meta = {
        "version": 1,
        "seed": seed,
        "vocab_size": 256,
        "symbols": {"pad": PAD, "bos": BOS, "bind": BIND, "recall": RECALL},
        "key": [KEY_LO, KEY_HI],
        "value": [VAL_LO, VAL_HI],
        "fill": [FILL_LO, FILL_HI],
        "loss": "1 only on the value that answers a recall. Latest bind wins.",
        "kinds": dict(zip(_BUILDERS, _WEIGHTS)),
        "train": train,
        "val": val,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=2_000_000)
    parser.add_argument("--val-pairs", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--out", type=Path, default=Path("data/kv"))
    parser.add_argument("--shard-episodes", type=int, default=8000)
    args = parser.parse_args()
    meta = synthesize(args.out, args.pairs, args.seed, args.val_pairs, args.shard_episodes)
    train = meta["train"]
    val = meta["val"]
    print(
        f"train pairs={train['pairs']} episodes={train['episodes']} tokens={train['tokens']} "
        f"shards={len(train['shards'])} val_pairs={val['pairs']} out={args.out}"
    )


if __name__ == "__main__":
    main()
