"""Triton fused add+RMSNorm vs PyTorch.

On CPU the kernels run under the Triton interpreter (``TRITON_INTERPRET=1``, set
before triton is imported — see ``run_interpreted`` below). The interpreter has no
bf16, so bf16 is checked on GPU only.
"""

import os
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(__file__)

CHECK = r"""
import torch
from specdecode.kernels.rmsnorm import add_rmsnorm, add_rmsnorm_ref, rmsnorm, rmsnorm_ref
dev = "{dev}"
for dt in {dtypes}:
    for shape in [(1, 64), (3, 100), (2, 5, 1000), (17, 2048)]:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(shape, generator=g).to(dt).to(dev)
        r = torch.randn(shape, generator=g).to(dt).to(dev)
        w = torch.randn(shape[-1], generator=g).to(dt).to(dev)
        tol = dict(atol=1e-2, rtol=1e-2) if dt != torch.float32 else dict(atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rmsnorm(x, w), rmsnorm_ref(x, w), **tol)
        y, s = add_rmsnorm(x, r, w)
        yr, sr = add_rmsnorm_ref(x, r, w)
        assert torch.equal(s, sr), "residual stream must be bit-exact"
        torch.testing.assert_close(y, yr, **tol)
print("OK")
"""


def run_interpreted(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def test_rmsnorm_kernels_interpreted_cpu():
    pytest.importorskip("triton")
    out = run_interpreted(CHECK.format(dev="cpu", dtypes="[torch.float32, torch.float16]"))
    assert "OK" in out


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_rmsnorm_kernels_cuda():
    exec(CHECK.format(dev="cuda", dtypes="[torch.float32, torch.float16, torch.bfloat16]"), {})


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_model_with_triton_norm_matches(tiny_dir):
    from specdecode.engine import load_model
    from specdecode.kernels.rmsnorm import enable_triton_rmsnorm

    m = load_model(tiny_dir, torch.bfloat16, "cuda")
    x = torch.randint(0, 320, (2, 50), device="cuda")
    with torch.inference_mode():
        ref = m(x)
        enable_triton_rmsnorm(True)
        try:
            out = m(x)
        finally:
            enable_triton_rmsnorm(False)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
