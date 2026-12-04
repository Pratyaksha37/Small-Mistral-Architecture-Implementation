# Mistral-style decoder in PyTorch

A small, inference-only transformer with grouped-query attention, split-half RoPE, RMSNorm, and a SwiGLU feed-forward network. It uses random weights and synthetic token IDs so you can inspect the decoder and reproduce its outputs offline.

Each attention layer keeps the most recent keys and values. As tokens leave the sliding window, the cache drops their entries and keeps the absolute positions of the tokens that remain. The default model has 426,624 parameters, two decoder layers, and a 64-token window.

## Run the example

With Python 3.10+ and PyTorch installed, run this from the repository root.

```sh
python3 scripts/smoke_test.py
```

The example processes a 70-token prompt and generates eight tokens. It compares full and chunked prompt processing, then checks that greedy decoding produces the same token IDs with and without the cache.

## Use the model

Install the package with `python3 -m pip install -e .` to import it from another script.

```python
import torch
from mistral import MistralModel, generate

torch.manual_seed(42)
model = MistralModel()
prompt = torch.tensor([[1, 2, 3]])
tokens = generate(model, prompt, max_new_tokens=8)
```

## Reproduce the checks

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
```

For the Hugging Face parity test, install `python3 -m pip install -e '.[parity]'` and run the same command. The test copies the same random weights into both implementations and compares logits at every token, including after the context crosses the attention window.

[Architecture](docs/architecture.md) · [Validation results](docs/validation.md) · [Limitations](docs/limitations.md)
