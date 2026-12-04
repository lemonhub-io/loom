"""One check: shape, finite logits, promotion writes, no future leak, cache continuation, backward."""

import argparse
from unittest.mock import patch

import torch

from loom import Loom, LoomCache, LoomConfig
from loom.config import resolve_device
from loom import scan


def _close(name: str, left: torch.Tensor, right: torch.Tensor) -> None:
    if torch.allclose(left, right, rtol=1e-5, atol=1e-5):
        return
    gap = (left - right).abs().max().item()
    raise SystemExit(f"{name} max_abs={gap}")


def _loss(logits: torch.Tensor, cache: LoomCache) -> torch.Tensor:
    # The final layer supplies terminal gradients. The earlier layer omits them.
    layer = cache.layers[-1]
    carried = layer.state.sum() + layer.slots_k.sum() + layer.slots_v.sum()
    return logits.square().mean() + 0.01 * carried


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, or auto")
    parser.add_argument("--require-native", action="store_true")
    args = parser.parse_args()
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        native = scan._load_cuda() if args.require_native else None
        err = scan._CUDA_ERR
    else:
        native = scan._load() if args.require_native else None
        err = scan._ERR
    if args.require_native and native is None:
        raise SystemExit(f"native {device.type} scan unavailable: {err}")

    torch.manual_seed(0)
    # CUDA exercises the row-tiled prefill, a partial checkpoint interval,
    # and a short prefix that runs through the single-block scan.
    time = 37 if device.type == "cuda" else 12
    config = LoomConfig(
        vocab_size=64,
        d_model=128 if device.type == "cuda" else 32,
        n_layers=2,
        n_heads=4,
        local_kernel=3,
        window=4,
        n_slots=8 if device.type == "cuda" else 2,
        ffn_mult=2,
    )
    model = Loom(config).to(device)
    model.train()
    token_ids = torch.randint(0, config.vocab_size, (2, time), device=device)

    logits, cache = model(token_ids)
    if logits.shape != (2, time, config.vocab_size):
        raise SystemExit(f"shape {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise SystemExit("nonfinite logits")
    memory = cache.layers[0]
    dh = config.d_model // config.n_heads
    if memory.length != config.window or cache.step != time:
        raise SystemExit(f"cache length={memory.length} step={cache.step}")
    if memory.state.shape != (2, config.n_heads, dh, dh):
        raise SystemExit(f"state {tuple(memory.state.shape)}")
    if not (memory.recency > 0).all():
        raise SystemExit("promotion did not fill the slow cache")
    reference = logits.detach()
    _loss(logits, cache).backward()
    if args.require_native and device.type == "cuda":
        with patch("loom.scan.fused_scan", return_value=None):
            eager, eager_cache = model(token_ids)
            grads = torch.autograd.grad(_loss(eager, eager_cache), tuple(model.parameters()))
        _close("eager CUDA logits", reference, eager)
        for (name, param), grad in zip(model.named_parameters(), grads):
            _close(f"eager CUDA gradient {name}", param.grad, grad)

    changed = token_ids.clone()
    changed[:, 8:] = torch.randint(0, config.vocab_size, (2, time - 8), device=device)
    with torch.inference_mode():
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
