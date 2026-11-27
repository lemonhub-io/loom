from dataclasses import dataclass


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
