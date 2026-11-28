# Repository Guidelines

## Project Structure

Loom is a Python and PyTorch sequence-model prototype. See `README.md` for the architecture and cache contract.

- `loom/model.py` defines the model, cache, and PyTorch scan. `loom/config.py` holds model defaults. `loom/scan.py` contains the optional fused CPU scan and its backward pass.
- `loom/synth.py` generates synthetic key-value recall episodes. `loom/data.py` loads shards and pads batches. `loom/train.py` trains and evaluates recall.
- `loom/smoke.py` is the model smoke check. `.github/workflows/smoke.yml` runs it on pushes and pull requests. Keep generated shards in `data/kv/` and checkpoints in `runs/`; both directories are Git-ignored.

## Setup and Development

Run commands from the repository root with Python 3.10 or newer. CI uses Python 3.12.

- `python -m venv .venv` creates an environment. Activate it with `source .venv/bin/activate`, then install CPU PyTorch with `python -m pip install 'torch>=2.2' --index-url https://download.pytorch.org/whl/cpu`.
- `python -m loom.synth` generates the training and validation shards. Use `--pairs` and `--val-pairs` to reduce the default dataset for local experiments.
- `python -m loom.train --data data/kv --steps 200` runs a bounded training experiment.

The fused scan compiles on first use for CPU float32 tensors with C++20-capable `g++`. The model falls back to the PyTorch scan if the extension is unavailable.

## Coding Style and Testing

Use four-space Python indentation, `snake_case` for functions and variables, and `PascalCase` for classes. Follow nearby type annotations and document tensor shapes where they matter. The repository has no configured formatter, linter, or coverage threshold.

- For model or scan changes, run `python -m loom.smoke` to check shapes, finite logits, cache writes, causality, chunk continuation, and backward execution.
- For data or training changes, run `python -m loom.train --check --data data/kv` against generated shards to check padding, answer alignment, and one optimizer step.

## Commits and Pull Requests

Use short imperative subjects in sentence case with a trailing period, such as `Run the smoke check on GitHub Actions.` In pull requests, describe the behavior change, report the relevant check, and link the issue if one exists.
