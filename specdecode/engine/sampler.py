"""Greedy, temperature, top-k and top-p sampling.

``logits_to_probs`` turns logits into the exact distribution a token is drawn
from. Greedy rows (temperature 0) become one-hot at the argmax, which makes the
speculative rejection-sampling rule reduce exactly to greedy verification.
Draft and target always go through this same function with the same params.
"""

from __future__ import annotations

import torch

from .sequence import SamplingParams


def params_to_tensors(
    params: list[SamplingParams], device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = torch.tensor([p.temperature for p in params], dtype=torch.float32, device=device)
    k = torch.tensor([p.top_k for p in params], dtype=torch.long, device=device)
    p_ = torch.tensor([p.top_p for p in params], dtype=torch.float32, device=device)
    return t, k, p_


def logits_to_probs(
    logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor
) -> torch.Tensor:
    """logits: [B, V] (or [B, S, V] with per-row params broadcast over S) -> probs (fp32)."""
    logits = logits.float()
    squeeze = False
    if logits.dim() == 2:
        logits = logits.unsqueeze(1)
        squeeze = True
    B, S, V = logits.shape
    greedy = (temperature <= 0).view(B, 1)
    t = torch.where(temperature > 0, temperature, torch.ones_like(temperature)).view(B, 1, 1)
    x = logits / t

    if bool((top_k > 0).any()):
        k = torch.where(top_k > 0, top_k.clamp(max=V), torch.full_like(top_k, V)).view(B, 1, 1)
        kth = x.sort(dim=-1, descending=True).values.gather(-1, (k - 1).expand(B, S, 1))
        x = x.masked_fill(x < kth, float("-inf"))

    if bool((top_p < 1.0).any()):
        sorted_x, idx = x.sort(dim=-1, descending=True)
        sp = sorted_x.softmax(-1)
        cum = sp.cumsum(-1)
        # drop a token if the mass strictly before it already reaches top_p (always keeps the first)
        drop = (cum - sp) >= top_p.view(B, 1, 1)
        sorted_x = sorted_x.masked_fill(drop, float("-inf"))
        x = torch.full_like(x, float("-inf")).scatter(-1, idx, sorted_x)

    probs = x.softmax(-1)
    if bool(greedy.any()):
        onehot = torch.zeros_like(probs).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        probs = torch.where(greedy.unsqueeze(-1), onehot, probs)
    return probs.squeeze(1) if squeeze else probs


def sample(probs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """probs: [B, V] -> [B] token ids."""
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def sample_from_logits(
    logits: torch.Tensor, params: list[SamplingParams], generator: torch.Generator | None = None
) -> torch.Tensor:
    if all(p.greedy for p in params):
        return logits.float().argmax(-1)
    t, k, p = params_to_tensors(params, logits.device)
    return sample(logits_to_probs(logits, t, k, p), generator)


def topk_logprobs(logits: torch.Tensor, temperature: torch.Tensor, k: int):
    """Soft labels for distillation: top-k of log_softmax(logits / T) (T=1 for greedy rows)."""
    t = torch.where(temperature > 0, temperature, torch.ones_like(temperature)).view(-1, 1)
    lp = torch.log_softmax(logits.float() / t, dim=-1)
    vals, ids = lp.topk(k, dim=-1)
    return ids, vals
