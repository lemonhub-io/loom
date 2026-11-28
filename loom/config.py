from dataclasses import dataclass

import torch


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(name)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"invalid device {name!r}; use auto, cpu, cuda, or cuda:N") from exc
    if device.type not in ("cpu", "cuda"):
        raise SystemExit(f"unsupported device {device}; use cpu or cuda")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in this PyTorch environment")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(f"CUDA device {device.index} is unavailable")
    return device


@dataclass
class LoomConfig:
    """Sizes for a Loom model.

    ``window`` is the verbatim copy span. ``n_slots`` is the slow cache.
    Token-token scores stay inside the window. The fast state is one
    matrix per head, width ``d_model / n_heads``.
    """

    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    local_kernel: int = 7
    window: int = 32
    n_slots: int = 8
    ffn_mult: int = 2
