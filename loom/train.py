"""Train Loom on synthetic recalls.

Loss is the next-token cross-entropy of the answer value only. The shard
marks that value with loss 1. The logit that predicts it is the previous
position. The cache is empty at the start of every batch, so episodes do
not share bindings.

`python -m loom.train --check` confirms that alignment on two real episodes
and takes one optimizer step. It does not write a checkpoint.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from loom import Loom, LoomConfig
from loom.config import resolve_device
from loom.data import append_key_contrasts, collate, iter_batches, load_meta, open_shard
from loom.transformer import Transformer, TransformerConfig, preset_config

Model = Loom | Transformer


def _recall_positions(supervise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = supervise.nonzero(as_tuple=True)
    if cols.numel() == 0 or int(cols.min()) == 0:
        raise RuntimeError("recall mask does not sit on an answer token")
    return rows, cols - 1


def _recall_loss(
    chosen: torch.Tensor, target: torch.Tensor, *, accuracy: bool,
    anchors: torch.Tensor | None = None, key_contrast: float = 0.0,
) -> tuple[torch.Tensor, int, int]:
    loss = F.cross_entropy(chosen, target)
    if anchors is not None:
        pairs = anchors.numel()
        values = torch.stack((target[anchors], target[-pairs:]), dim=-1)
        original = chosen[anchors].gather(1, values).float()
        alternate = chosen[-pairs:].gather(1, values).float()
        margins = torch.cat((original[:, 1] - original[:, 0], alternate[:, 0] - alternate[:, 1]))
        loss = loss + key_contrast * F.softplus(margins).mean()
        chosen, target = chosen[:-pairs], target[:-pairs]
    hits = int((chosen.detach().argmax(-1) == target).sum().item()) if accuracy else 0
    return loss, target.numel(), hits


def recall_stats(
    logits: torch.Tensor, tokens: torch.Tensor, supervise: torch.Tensor
) -> tuple[torch.Tensor, int, int]:
    rows, positions = _recall_positions(supervise)
    return _recall_loss(logits[rows, positions], tokens[rows, positions + 1], accuracy=True)


def _recall_forward(
    model: Model,
    tokens: torch.Tensor,
    supervise: torch.Tensor,
    device: torch.device,
    *,
    accuracy: bool,
    amp_dtype: torch.dtype | None = None,
    anchors: torch.Tensor | None = None,
    key_contrast: float = 0.0,
) -> tuple[torch.Tensor, int, int]:
    rows, positions = _recall_positions(supervise)
    target = tokens[rows, positions + 1]
    if device.type == "cuda":
        packed = torch.stack((rows, positions, target)).to(device, non_blocking=True)
        rows, positions, target = packed.unbind()
        tokens = tokens.to(device, non_blocking=True)
        if anchors is not None:
            anchors = anchors.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        chosen, _ = model(tokens, logit_positions=(rows, positions))
        return _recall_loss(chosen, target, accuracy=accuracy, anchors=anchors, key_contrast=key_contrast)


def _precision_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if precision == "fp32":
        return None
    if device.type != "cuda":
        raise SystemExit(f"{precision} mixed precision requires CUDA")
    if precision == "fp16":
        return torch.float16
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise SystemExit(f"{device} does not support bfloat16")
    return torch.bfloat16


def _grad_scaler(amp_dtype: torch.dtype | None):
    if amp_dtype != torch.float16:
        return None
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def _backward(loss, optimizer, scaler) -> None:
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)


def _step(optimizer, scaler) -> None:
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()


def _adamw(model: Model, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, quiet = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (decay if param.ndim >= 2 else quiet).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": quiet, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=model.embed.weight.is_cuda or None,
    )


def _set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = lr


def _alignment_probe() -> None:
    tokens = torch.tensor([[1, 3, 10, 130, 0]])
    supervise = torch.tensor([[False, False, False, True, False]])
    logits = torch.zeros(1, 5, 256)
    logits[0, 2, 130] = 30.0
    logits[0, 3, 4] = 30.0
    loss, count, hits = recall_stats(logits, tokens, supervise)
    if count != 1 or hits != 1 or loss.item() > 1e-3:
        raise SystemExit(f"answer alignment loss={loss.item()} count={count} hits={hits}")
    shifted = torch.tensor([[False, False, True, False, False]])
    bad, _, _ = recall_stats(logits, tokens, shifted)
    if bad.item() < 1.0:
        raise SystemExit("alignment probe cannot see a shifted label")


def _probe_indices(offsets: torch.Tensor) -> list[int]:
    n = int(offsets.numel()) - 1
    lengths = [int(offsets[i + 1] - offsets[i]) for i in range(n)]
    order = sorted(range(n), key=lambda i: lengths[i])
    mid = order[len(order) // 2]
    other = next((i for i in order if lengths[i] != lengths[mid]), None)
    if other is None:
        raise SystemExit("shard episodes are all one length")
    return [mid, other]


def run_check(
    root: Path,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    model: Model | None = None,
    require_native: bool = False,
    key_contrast: float = 0.0,
) -> None:
    device = device or torch.device("cpu")
    if model is None:
        torch.manual_seed(0)
        model = Loom(LoomConfig())
    model = model.to(device)
    _alignment_probe()
    meta = load_meta(root)
    if meta["vocab_size"] != model.config.vocab_size:
        raise SystemExit("vocab mismatch")
    recall = meta["symbols"]["recall"]
    bos = meta["symbols"]["bos"]
    key_lo, key_hi = meta["key"]
    val_lo, val_hi = meta["value"]
    shard_name = meta["train"]["shards"][0]
    tokens_row, loss_row, offsets = open_shard(root / shard_name)
    indices = _probe_indices(offsets)
    tokens, supervise, lengths = collate(tokens_row, loss_row, offsets, indices)
    if int(tokens.shape[1]) != max(lengths):
        raise SystemExit("batch width is not the longer episode")
    for row, index in enumerate(indices):
        start, end = int(offsets[index]), int(offsets[index + 1])
        if not torch.equal(tokens[row, : end - start], tokens_row[start:end].long()):
            raise SystemExit("batch dropped episode tokens")
    short = lengths.index(min(lengths))
    pad = tokens.shape[1] - lengths[short]
    if pad < 1 or tokens[short, lengths[short] :].any() or supervise[short, lengths[short] :].any():
        raise SystemExit("short episode was not right-padded with zeros")
    if not torch.equal(tokens[:, 0], torch.full((tokens.size(0),), bos)):
        raise SystemExit("row does not start at BOS")
    rows, cols = supervise.nonzero(as_tuple=True)
    if int(supervise.sum()) != int(cols.numel()):
        raise SystemExit("dropped a supervised token")
    for row, col in zip(rows.tolist(), cols.tolist()):
        if col < 2:
            raise SystemExit("supervised token is not a recall value")
        key = int(tokens[row, col - 1])
        value = int(tokens[row, col])
        if tokens[row, col - 2].item() != recall or not (
            key_lo <= key < key_hi and val_lo <= value < val_hi
        ):
            raise SystemExit("supervised token is not a recall value")

    model.train()
    anchors = None
    original_count = int(cols.numel())
    if key_contrast:
        tokens, supervise, anchors = append_key_contrasts(tokens, supervise, random.Random(0))
        if anchors is None:
            raise SystemExit("check batch has no eligible key contrast")
        rows, cols = supervise.nonzero(as_tuple=True)
        for anchor, alternate in zip(anchors.tolist(), range(original_count, cols.numel())):
            left, right = int(rows[anchor]), int(rows[alternate])
            answer = int(cols[anchor])
            if (
                answer != int(cols[alternate])
                or not torch.equal(tokens[left, :answer - 1], tokens[right, :answer - 1])
                or tokens[left, answer - 1] == tokens[right, answer - 1]
                or tokens[left, answer] == tokens[right, answer]
            ):
                raise SystemExit("key contrast must share its prefix and change both key and answer")
        anchors = anchors.to(device)
    opt = _adamw(model, lr=3e-4, weight_decay=0.1)
    scaler = _grad_scaler(amp_dtype)
    started = time.perf_counter()
    loss, count, _hits = _recall_forward(
        model, tokens, supervise, device, accuracy=False, amp_dtype=amp_dtype,
        anchors=anchors, key_contrast=key_contrast,
    )
    device_tokens = tokens.to(device)
    rows, cols = rows.to(device), cols.to(device)
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
    ):
        logits, _ = model(device_tokens)
        spec, _n, _hits = _recall_loss(
            logits[rows, cols - 1], device_tokens[rows, cols], accuracy=False,
            anchors=anchors, key_contrast=key_contrast,
        )
        prefix = device_tokens.shape[1] // 2
        changed = device_tokens.clone()
        changed[:, prefix:] = (changed[:, prefix:] + 1) % model.config.vocab_size
        perturbed, _ = model(changed)
        torch.testing.assert_close(perturbed[:, :prefix], logits[:, :prefix])
        if require_native:
            from unittest.mock import patch

            with patch("loom.scan.fused_scan", return_value=None):
                eager, _ = model(device_tokens)
            tolerance = 1e-5 if amp_dtype is None else 3 * torch.finfo(amp_dtype).eps
            torch.testing.assert_close(eager, logits, atol=tolerance, rtol=tolerance)
        if key_contrast and isinstance(model, Loom):
            last = (
                torch.arange(device_tokens.shape[0], device=device),
                torch.full((device_tokens.shape[0],), -1, device=device),
            )
            _, cache = model(device_tokens[:, :prefix], logit_positions=last)
            selected, _ = model(device_tokens[:, prefix:], cache, logit_positions=last)
            tolerance = 1e-5 if amp_dtype is None else 3 * torch.finfo(amp_dtype).eps
            torch.testing.assert_close(selected, logits[last], atol=tolerance, rtol=tolerance)
    tolerance = 1e-5 if amp_dtype is None else torch.finfo(amp_dtype).eps
    if count != original_count or not torch.allclose(loss, spec, atol=tolerance) or not torch.isfinite(loss):
        raise SystemExit(f"recall loss mismatch loss={loss.item()} count={count}")
    _backward(loss, opt, scaler)
    for name, param in model.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise SystemExit(f"nonfinite gradient {name}")
    if model.embed.weight.grad.abs().sum().item() == 0:
        raise SystemExit("no gradient on the embedding")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    _step(opt, scaler)
    sec = time.perf_counter() - started
    print(
        f"ok check model={type(model).__name__} params={sum(p.numel() for p in model.parameters())} "
        f"loss={loss.item():.4f} pairs={count} width={tokens.shape[1]} "
        f"key_contrasts={0 if anchors is None else anchors.numel()} "
        f"sec={sec:.1f}"
    )


def evaluate(
    model: Model, root: Path, episodes: int, batch_episodes: int, seed: int, device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> tuple[float, float, int]:
    total_loss = 0.0
    total_count = 0
    total_hits = 0
    seen = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for tokens, supervise, _lengths in iter_batches(root, "val", batch_episodes, seed):
            loss, count, hits = _recall_forward(
                model, tokens, supervise, device, accuracy=True, amp_dtype=amp_dtype
            )
            total_loss += float(loss.item()) * count
            total_count += count
            total_hits += hits
            seen += tokens.size(0)
            if seen >= episodes:
                break
    model.train(was_training)
    if total_count == 0:
        raise SystemExit("validation split has no recall")
    return total_loss / total_count, total_hits / total_count, total_count


def save_checkpoint(
    path: Path, model: Model, opt: torch.optim.Optimizer, step: int, scaler=None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "architecture": "loom" if isinstance(model, Loom) else "transformer",
        "config": asdict(model.config),
        "model": model.state_dict(),
        "optim": opt.state_dict(),
    }
    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()
    pending = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, pending)
    pending.replace(path)


def _make_model(args: argparse.Namespace, checkpoint: dict | None = None) -> Model:
    if checkpoint is not None:
        architecture = checkpoint.get("architecture", "loom")
        if args.model is not None and args.model != architecture:
            raise SystemExit(f"checkpoint architecture is {architecture}")
        if architecture == "transformer":
            return Transformer(TransformerConfig(**checkpoint["config"]))
        return Loom(LoomConfig(**checkpoint["config"]))
    if args.model == "transformer":
        return Transformer(preset_config(args.preset))
    if args.preset == "2m":
        return Loom(LoomConfig(d_model=160, n_heads=5, n_layers=5, ffn_mult=3))
    if args.preset == "8m":
        return Loom(LoomConfig(d_model=256, n_heads=8, n_layers=8, ffn_mult=3))
    return Loom(LoomConfig())


def _require_native(model: Model, device: torch.device) -> None:
    from loom import scan

    if not isinstance(model, Loom) or device.type != "cuda":
        raise SystemExit("--require-native needs Loom on CUDA")
    if scan._load_cuda() is None:
        raise SystemExit(f"native CUDA scan could not load: {scan._CUDA_ERR}")


def train(args: argparse.Namespace, *, before_shard: Callable[[Path], None] | None = None) -> None:
    root = args.data
    meta = load_meta(root)
    device = resolve_device(args.device)
    amp_dtype = _precision_dtype(args.precision, device)
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    torch.manual_seed(args.seed)
    model = _make_model(args, ckpt)
    if meta["vocab_size"] != model.config.vocab_size:
        raise SystemExit("vocab mismatch")
    if args.require_native:
        _require_native(model, device)
    model = model.to(device)
    opt = _adamw(model, args.lr, args.weight_decay)
    scaler = _grad_scaler(amp_dtype)
    step = 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optim_state = ckpt["optim"]
        for group in optim_state["param_groups"]:
            group["fused"] = opt.defaults["fused"]
            group["foreach"] = opt.defaults["foreach"]
        opt.load_state_dict(optim_state)
        if scaler is not None and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
    if args.steps < 1:
        raise SystemExit("pass --steps")
    params = sum(p.numel() for p in model.parameters())
    print(
        f"model={type(model).__name__} params={params} device={device} "
        f"precision={args.precision} step={step} steps={args.steps} "
        f"batch={args.batch} data={root} key_contrast={args.key_contrast}"
    )
    if step >= args.steps:
        raise SystemExit(f"checkpoint step {step} is already at {args.steps}")
    model.train()
    epoch = 0
    dataset_tokens = 0
    started = time.perf_counter()
    while step < args.steps:
        progress = False
        for tokens, supervise, lengths in iter_batches(
            root, "train", args.batch, args.seed + epoch, before_shard=before_shard
        ):
            progress = True
            step += 1
            dataset_tokens += sum(lengths)
            warmup = args.warmup
            scale = 1.0 if warmup < 1 else min(1.0, step / warmup)
            _set_lr(opt, args.lr * scale)
            log_step = step == 1 or step % args.log_every == 0 or step == args.steps
            anchors = None
            if args.key_contrast:
                rng = random.Random(args.seed + step)
                tokens, supervise, anchors = append_key_contrasts(tokens, supervise, rng)
            opt.zero_grad(set_to_none=True)
            loss, count, hits = _recall_forward(
                model, tokens, supervise, device, accuracy=log_step, amp_dtype=amp_dtype,
                anchors=anchors, key_contrast=args.key_contrast,
            )
            if not torch.isfinite(loss):
                raise SystemExit(f"nonfinite loss at step {step}")
            _backward(loss, opt, scaler)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            _step(opt, scaler)
            if log_step:
                loss_value = loss.item()
                seconds = time.perf_counter() - started
                print(
                    f"step={step} loss={loss_value:.4f} acc={hits / count:.3f} "
                    f"pairs={count} lr={args.lr * scale:.2e} elapsed_s={seconds:.2f} "
                    f"dataset_tok_s={dataset_tokens / seconds:.0f}"
                )
            if args.val_every and (step % args.val_every == 0 or step == args.steps):
                val_loss, val_acc, val_count = evaluate(
                    model, root, args.val_episodes, args.batch, args.seed + 10_000, device, amp_dtype
                )
                print(
                    f"val step={step} loss={val_loss:.4f} acc={val_acc:.3f} pairs={val_count}"
                )
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(args.ckpt, model, opt, step, scaler)
            if step >= args.steps:
                break
        if not progress:
            raise SystemExit("training split has no episodes")
        epoch += 1


def main(*, before_shard: Callable[[Path], None] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/kv"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=0)
    parser.add_argument("--val-episodes", type=int, default=32)
    parser.add_argument("--ckpt", type=Path, default=Path("runs/kv/last.pt"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--key-contrast", type=float, default=0.0, metavar="WEIGHT")
    parser.add_argument("--model", choices=("loom", "transformer"))
    parser.add_argument("--preset", choices=("2m", "8m"))
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.batch < 1:
        raise SystemExit("batch must be at least 1")
    if not math.isfinite(args.key_contrast) or args.key_contrast < 0:
        raise SystemExit("--key-contrast must be finite and nonnegative")
    if args.check:
        device = resolve_device(args.device)
        torch.manual_seed(args.seed)
        model = _make_model(args)
        if args.require_native:
            _require_native(model, device)
        run_check(
            args.data, device, _precision_dtype(args.precision, device), model,
            args.require_native, args.key_contrast,
        )
        return
    if args.steps is None:
        raise SystemExit("pass --steps, or --check")
    train(args, before_shard=before_shard)


if __name__ == "__main__":
    main()
