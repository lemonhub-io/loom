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

`forward(token_ids, cache)` scans `step`. Per layer: conv tail, fast matrix, window keys and values, slots, recency, and a length. The cache also keeps a token counter so recency stays aligned across chunks. Size does not depend on `T`.

One length is shared by the whole batch. Ragged batches are outside this prototype.

A later chunk started from the returned cache matches the same tokens run in one call. A chunkwise kernel of the gated delta rule has to match this scan.

## Cost

Per token, per layer: `O(K D + D^2 + D^2 / H + (W + M) D)`. The matrix update is `O(D^2 / H)`, constant in context. There is no `T × T` score.

Default sizes (`D=128`, `H=4`, `L=4`, `K=7`, `W=32`, `M=8`): about 15k floats per layer, 0.23 MB per stream at any context length.

## Lineage

Residual stream and SwiGLU from the Transformer. Local strand is a plain causal convolution. The fast state is the gated delta rule. The slow bank is a small explicit cache filled on reconstruction miss, not a second attention mixed into the window.

## Not in this prototype

No training loop and no parallel scan. `forward` is the reference.

## Check

`python -m loom.smoke`

One pass: logit shape, finite outputs, the slow cache actually fills, future tokens do not change past logits, a split sequence continued from the cache matches one full forward, and backward runs.
