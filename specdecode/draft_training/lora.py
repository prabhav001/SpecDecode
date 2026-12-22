"""Minimal LoRA: W x + (alpha / r) * B A x, B initialised to zero; merged back before saving."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        delta = (x.to(self.lora_a.dtype) @ self.lora_a.t()) @ self.lora_b.t()
        return self.base(x) + (delta * self.scale).to(x.dtype)

    def merged(self) -> nn.Linear:
        w = self.base.weight.data.float() + self.scale * (self.lora_b @ self.lora_a)
        self.base.weight.data.copy_(w.to(self.base.weight.dtype))
        return self.base


def apply_lora(
    model: nn.Module, r: int = 16, alpha: float = 32.0, targets=DEFAULT_TARGETS
) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for _, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                lora = LoRALinear(child, r, alpha)
                setattr(mod, child_name, lora)
                params += [lora.lora_a, lora.lora_b]
    return params


def merge_lora(model: nn.Module) -> nn.Module:
    for _, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                setattr(mod, child_name, child.merged())
    return model
