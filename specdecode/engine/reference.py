"""Step 1 reference loops: no cache, and a contiguous KV cache. Greedy only.

These are the ground truth the paged / batched / speculative engine is compared to
(after they themselves are compared to Hugging Face).
"""

from __future__ import annotations

import torch

from .attention import ContiguousKV
from .model import TransformerLM


@torch.inference_mode()
def generate_no_cache(model: TransformerLM, prompt: list[int], max_new_tokens: int) -> list[int]:
    dev = next(model.parameters()).device
    ids = list(prompt)
    for _ in range(max_new_tokens):
        logits = model(torch.tensor([ids], device=dev))[0, -1]
        ids.append(int(logits.float().argmax()))
    return ids[len(prompt) :]


@torch.inference_mode()
def generate_contiguous(model: TransformerLM, prompt: list[int], max_new_tokens: int) -> list[int]:
    """Prefill once, then one token per step through a growing contiguous cache."""
    dev = next(model.parameters()).device
    cache = ContiguousKV(model.cfg.num_hidden_layers)
    x = torch.tensor([prompt], device=dev)
    pos = torch.arange(len(prompt), device=dev)[None]
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(x, pos, cache)[0, -1]
        tok = int(logits.float().argmax())
        out.append(tok)
        x = torch.tensor([[tok]], device=dev)
        pos = torch.tensor([[cache.length]], device=dev)
    return out
