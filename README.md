# Loom

A small sequence model whose mixing rules make the usual Transformer failures inexpressible.

Self-attention is one operator asked to bind neighbors, compress history, and copy one earlier token. That is why it is quadratic, why position is glued on afterwards, why it cannot erase one stored binding, and why the inference cache grows with the context.

A Loom layer asks one content question, `q`, and gives it three stores. It does not score a token against another token outside a fixed window.

## Layer

Pre-norm residual. Three reads share the normalized vector, then independent sigmoid gates (weights and biases start at 0, so each gate starts at 1/2). Then a SwiGLU, which is only a per-token map.

Local. Causal depthwise convolution of width `K`, then SiLU and a pointwise linear. Order lives in the kernel.

Fast state. One matrix per head, `S ∈ R^{d_h × d_h}`. `k` and `q` are unit vectors. `β = sigmoid(·)` starts near 0.27. `γ = exp(-softplus(·))` starts near 0.98.

```
S = γ S
y = S q
S = S (I - β k k^T) + β v k^T
```

The read happens before the write, so the current binding is stored for later tokens. The rank-1 term erases the old value of this key before writing the new one. A diagonal recurrence cannot do that.

Slow cache. `M` key-value slots, empty at start. They do not share a softmax with the window. A slot is written only on a fast miss, using the state from after the decay and before the write:

```
rel = ||S k - v|| / (||v|| + eps)
p = sigmoid(4 * (rel - 0.5))
```

`p` mixes `(k, v)` into the least-recently written slot. Empty slots have recency 0, so they are filled first. The slot key is re-normalized. An empty bank contributes nothing to the read. `rel` stays in the graph, so a later loss can change how often misses promote.

Copy. Softmax over the last `W` tokens only, with a learned bias on distance (`0` = current token). Its output is added to the slot read, then projected. No absolute position.

## Cache

`forward(token_ids, cache)` runs one chunk per layer. Projections, convolution, the gates, and the FFN run over the chunk. Window attention shares overlapping key and value blocks across groups of queries. The fast matrix and the slot bank run in token order because each step reads the previous matrix. The fused CPU and CUDA scans keep per-token history only when gradients are enabled and needed.

Per layer the cache is the conv tail, the fast matrix, the window keys and values, the slots, recency, and a length, plus a token counter. Cache storage in inference does not depend on `T`.

One length is shared by the whole batch. Ragged batches are outside this prototype.

A later chunk started from the returned cache matches the same tokens run in one call. The scan order is that contract.

## Cost

Per token, per layer: `O(K D + D^2 + D^2 / H + (W + M) D)`. The matrix update is `O(D^2 / H)`, constant in context. There is no `T × T` score.

Default sizes (`D=128`, `H=4`, `L=4`, `K=7`, `W=32`, `M=8`): about 15k floats per layer, 0.23 MB per stream at any context length.

## Lineage

Residual stream and SwiGLU from the Transformer. Local strand is a plain causal convolution. The fast state is the gated delta rule. The slow bank is a small explicit cache filled on reconstruction miss, not a second attention mixed into the window.

## Not in this prototype

The matrix recurrence is still sequential. A parallel scan has to match that order.

## Data

`python -m loom.synth` writes 2,000,000 training recalls and 10,000 validation recalls to `data/kv/`. That directory is not committed.

A bind is `bind key value`. A recall is `recall key value`. Keys are ids 5–124, values 125–244, filler 245–254. Loss is 1 only on the answer value. The label is the latest bind of that key. Episodes mix interleaved recall, overwrite, a gap longer than the default window, and consecutive-key interference.

Shards are `train-*.pt` and `val-*.pt` with `tokens` (uint8), `loss` (uint8), and `offsets` (int64). `meta.json` has the counts.

## Train

`python -m loom.train --data data/kv --steps 200`

200 steps is a first look, not a pass over the 2,000,000 recalls. Each batch row is one episode, right-padded with id 0. The cache starts empty for that batch. Training and validation compute vocabulary logits only at positions immediately before supervised answer tokens. The answer is the token whose shard loss is 1: the latest value bound to that key.

The model is the default `LoomConfig`. The window is 32, so a delay gap is outside the copy span, and there are 8 slots, so a long episode does not fit in the slow cache.

`--val-every 50` scores 32 validation episodes and prints recall accuracy. `--resume runs/kv/last.pt` restores the weights and the step count. The data order starts again. Checkpoints are not committed.

`python -m loom.train --check` confirms the answer alignment on two real episodes and takes one optimizer step.

## CUDA

Install an NVIDIA driver and a CUDA-enabled PyTorch build. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

The fused scan also needs a CUDA toolkit with `nvcc`, a compatible host C++ compiler, and Ninja. After installing PyTorch, install Loom with `python -m pip install -e ".[cuda]"`. The extension builds on first use. If compilation is unavailable, Loom uses the PyTorch scan on the same CUDA device.

```sh
python -m loom.train --device cuda:0 --precision bf16 --data data/kv --steps 200
python -m loom.smoke --device cuda:0 --require-native
```

Training defaults to `--device auto --precision fp32`. Choose `fp16` for CUDA mixed precision with gradient scaling, or `bf16` on supported GPUs. The recurrent state and slot cache use FP32 in both mixed-precision modes. The CUDA smoke check compares fused logits and parameter gradients with the PyTorch CUDA scan and checks cache continuation.

## Check

`python -m loom.smoke`

One pass: logit shape, finite outputs, the slow cache actually fills, future tokens do not change past logits, a split sequence continued from the cache matches one full forward, and backward runs.
