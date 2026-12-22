"""Weight-only quantization: INT8 per output channel, INT4 in groups of 128.

The linear layers dequantize on the fly in plain PyTorch. That gives correct
perplexity numbers; it is *not* fast (speed needs a fused dequant-matmul kernel,
see docs/PLAN.md). Memory is really saved: only int8/uint8 + scales are stored.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- INT8, per channel
def quantize_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric: scale = max|w| / 127 per output row. Returns (int8 [out, in], fp scale [out])."""
    wf = w.float()
    scale = wf.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.round(wf / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    return (q.float() * scale.float()[:, None]).to(dtype)


# ------------------------------------------------------------ INT4, groups of 128
def quantize_int4(w: torch.Tensor, group_size: int = 128):
    """Asymmetric per-group (scale, zero point), two 4-bit values packed per byte.

    Returns (packed uint8 [out, in/2], scale fp16 [out, in/g], zero uint8 [out, in/g]).
    """
    out_f, in_f = w.shape
    if in_f % group_size or group_size % 2:
        raise ValueError(f"in_features {in_f} must be divisible by group_size {group_size}")
    wg = w.float().view(out_f, in_f // group_size, group_size)
    wmin = wg.amin(-1).clamp(max=0)
    wmax = wg.amax(-1).clamp(min=0)
    scale = ((wmax - wmin) / 15.0).clamp_min(1e-8)
    zero = torch.round(-wmin / scale).clamp(0, 15)
    q = torch.round(wg / scale[..., None] + zero[..., None]).clamp(0, 15).to(torch.uint8).view(out_f, in_f)
    packed = q[:, 0::2] | (q[:, 1::2] << 4)
    return packed, scale.to(torch.float16), zero.to(torch.uint8)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack([lo, hi], dim=-1).view(packed.shape[0], -1)


def dequantize_int4(packed, scale, zero, group_size: int = 128, dtype=torch.bfloat16) -> torch.Tensor:
    q = unpack_int4(packed).float()
    out_f, in_f = q.shape
    qg = q.view(out_f, in_f // group_size, group_size)
    w = (qg - zero.float()[..., None]) * scale.float()[..., None]
    return w.view(out_f, in_f).to(dtype)


# ---------------------------------------------------------------------- modules
class Int8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        q, s = quantize_int8(linear.weight.data)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", s)
        self.bias = (
            None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)
        )
        self.in_features, self.out_features = linear.in_features, linear.out_features

    def forward(self, x):
        return F.linear(x, dequantize_int8(self.qweight, self.scale, x.dtype), self.bias)


class Int4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, group_size: int = 128):
        super().__init__()
        p, s, z = quantize_int4(linear.weight.data, group_size)
        self.group_size = group_size
        self.register_buffer("packed", p)
        self.register_buffer("scale", s)
        self.register_buffer("zero", z)
        self.bias = (
            None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)
        )
        self.in_features, self.out_features = linear.in_features, linear.out_features

    def forward(self, x):
        w = dequantize_int4(self.packed, self.scale, self.zero, self.group_size, x.dtype)
        return F.linear(x, w, self.bias)


def quantize_model(model: nn.Module, scheme: str, group_size: int = 128, skip=("lm_head",)) -> nn.Module:
    """Replace every nn.Linear (except ``skip``) in place. scheme: 'int8' | 'int4' | 'fp16'/'bf16' (no-op)."""
    if scheme in ("fp16", "bf16", "none"):
        return model
    targets = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and not any(n.endswith(s) for s in skip)
    ]
    for name, lin in targets:
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        child = name.rsplit(".", 1)[-1]
        if scheme == "int8":
            new = Int8Linear(lin)
        elif scheme == "int4":
            new = Int4Linear(lin, group_size)
        else:
            raise ValueError(scheme)
        setattr(parent, child, new)
    return model


def weight_bytes(model: nn.Module) -> int:
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total
