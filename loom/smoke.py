"""One check: shape, finite logits, promotion writes, no future leak, cache continuation, backward."""

import torch

from loom import Loom, LoomConfig


def _close(name: str, left: torch.Tensor, right: torch.Tensor) -> None:
    if torch.allclose(left, right, rtol=1e-5, atol=1e-5):
        return
    gap = (left - right).abs().max().item()
    raise SystemExit(f"{name} max_abs={gap}")


def main() -> None:
    torch.manual_seed(0)
    config = LoomConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        local_kernel=3,
        window=4,
        n_slots=2,
        ffn_mult=2,
    )
    model = Loom(config)
    model.train()
    token_ids = torch.randint(0, config.vocab_size, (2, 12))

    logits, cache = model(token_ids)
    if logits.shape != (2, 12, config.vocab_size):
        raise SystemExit(f"shape {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise SystemExit("nonfinite logits")
    memory = cache.layers[0]
    dh = config.d_model // config.n_heads
    if memory.length != config.window or cache.step != 12:
        raise SystemExit(f"cache length={memory.length} step={cache.step}")
    if memory.state.shape != (2, config.n_heads, dh, dh):
        raise SystemExit(f"state {tuple(memory.state.shape)}")
    if not (memory.recency > 0).all():
        raise SystemExit("promotion did not fill the slow cache")
    reference = logits.detach()
    logits.sum().backward()

    changed = token_ids.clone()
    changed[:, 8:] = torch.randint(0, config.vocab_size, (2, 4))
    with torch.no_grad():
        leaked, _ = model(changed)
        prefix, prefix_cache = model(token_ids[:, :5])
        suffix, _ = model(token_ids[:, 5:], prefix_cache)
    _close("causality", reference[:, :8], leaked[:, :8])
    _close("prefix", reference[:, :5], prefix)
    _close("continuation", reference[:, 5:], suffix)

    params = sum(p.numel() for p in model.parameters())
    print(
        f"ok params={params} logits={tuple(reference.shape)} "
        f"cache_len={memory.length} step={cache.step}"
    )


if __name__ == "__main__":
    main()
