"""Fused residual-add + RMSNorm in Triton.

Unfused PyTorch does three passes over the hidden state (add, square-mean, scale);
this kernel reads ``x`` and ``residual`` once and writes the new residual and the
normalised output once: 2 reads + 2 writes of ``[tokens, hidden]`` (+ the weight).

Rounding mirrors the PyTorch / HF reference exactly:
    s = round_to_dtype(x + r)                      (the new residual stream)
    y = round(w * round(s_fp32 * rstd))            (``weight * h.to(dtype)``)
so the kernel is a drop-in replacement for ``engine.model.RMSNorm``.

Runs on CUDA, and on CPU under ``TRITON_INTERPRET=1`` (used by the CPU tests).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - e.g. Windows without triton
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_kernel(X, W, Y, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        w = tl.load(W + cols, mask=mask, other=0.0)
        h = (x * rstd).to(w.dtype)
        tl.store(Y + row * stride_y + cols, (w * h).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_rmsnorm_kernel(
        X, R, W, Y, R_OUT, stride_x, stride_r, stride_y, stride_ro, N, eps, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0)
        r = tl.load(R + row * stride_r + cols, mask=mask, other=0.0)
        s = x + r  # in the input dtype, like PyTorch's residual add
        tl.store(R_OUT + row * stride_ro + cols, s, mask=mask)
        sf = s.to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(sf * sf, axis=0) / N + eps)
        w = tl.load(W + cols, mask=mask, other=0.0)
        h = (sf * rstd).to(w.dtype)
        tl.store(Y + row * stride_y + cols, (w * h).to(Y.dtype.element_ty), mask=mask)


def _rows(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]).contiguous()


def _block(n: int) -> int:
    return triton.next_power_of_2(n)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x2 = _rows(x)
    y = torch.empty_like(x2)
    n = x2.shape[-1]
    _rmsnorm_kernel[(x2.shape[0],)](x2, w, y, x2.stride(0), y.stride(0), n, eps, BLOCK=_block(n))
    return y.view_as(x)


def add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    """Returns (rmsnorm(x + residual) * w, x + residual)."""
    x2, r2 = _rows(x), _rows(residual)
    y = torch.empty_like(x2)
    r_out = torch.empty_like(x2)
    n = x2.shape[-1]
    _add_rmsnorm_kernel[(x2.shape[0],)](
        x2, r2, w, y, r_out, x2.stride(0), r2.stride(0), y.stride(0), r_out.stride(0), n, eps, BLOCK=_block(n)
    )
    return y.view_as(x), r_out.view_as(x)


# ---------------------------------------------------------------- references
def rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


def add_rmsnorm_ref(x, residual, w, eps: float = 1e-6):
    s = x + residual
    return rmsnorm_ref(s, w, eps), s


def enable_triton_rmsnorm(enabled: bool = True) -> None:
    """Route every ``engine.model.RMSNorm`` through these kernels (CUDA, inference only)."""
    from specdecode.engine.model import RMSNorm

    RMSNorm.use_triton = enabled and HAS_TRITON
