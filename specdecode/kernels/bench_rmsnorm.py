"""Kernel benchmark: Triton fused add+RMSNorm vs eager PyTorch vs torch.compile.

    python -m specdecode.kernels.bench_rmsnorm --hidden 2048 --out bench_results/kernel_rmsnorm.json

Reports time (triton.testing.do_bench: warm-up + many reps, median) and achieved
memory bandwidth as a share of the GPU's peak.
"""

from __future__ import annotations

import argparse
import json

import torch

from specdecode.bench.env import collect_env, gpu_peak_bandwidth_gbs
from specdecode.kernels.rmsnorm import add_rmsnorm, add_rmsnorm_ref


def bytes_moved(tokens: int, hidden: int, elem: int) -> int:
    # read x, read residual, write y, write new residual (+ the weight once)
    return (4 * tokens * hidden + hidden) * elem


def main():
    import triton

    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 32, 128, 512, 2048, 8192])
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--peak-gbs", type=float, default=None, help="override peak memory bandwidth (GB/s)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dt = getattr(torch, args.dtype)
    peak = args.peak_gbs or gpu_peak_bandwidth_gbs()
    compiled = torch.compile(add_rmsnorm_ref)
    rows = []
    for t in args.tokens:
        x = torch.randn(t, args.hidden, device="cuda", dtype=dt)
        r = torch.randn_like(x)
        w = torch.randn(args.hidden, device="cuda", dtype=dt)
        res = {"tokens": t, "hidden": args.hidden}
        for name, fn in [("eager", add_rmsnorm_ref), ("compile", compiled), ("triton", add_rmsnorm)]:
            ms = triton.testing.do_bench(lambda fn=fn, x=x, r=r, w=w: fn(x, r, w), warmup=25, rep=200)
            gbs = bytes_moved(t, args.hidden, x.element_size()) / (ms * 1e-3) / 1e9
            res[name] = {"ms": ms, "gb_s": gbs, "pct_peak": (100 * gbs / peak) if peak else None}
        res["speedup_vs_eager"] = res["eager"]["ms"] / res["triton"]["ms"]
        res["speedup_vs_compile"] = res["compile"]["ms"] / res["triton"]["ms"]
        rows.append(res)
        print(
            f"T={t:6d}  eager {res['eager']['ms'] * 1e3:8.1f}us  "
            f"compile {res['compile']['ms'] * 1e3:8.1f}us  "
            f"triton {res['triton']['ms'] * 1e3:8.1f}us  ({res['triton']['gb_s']:.0f} GB/s"
            + (f", {res['triton']['pct_peak']:.0f}% of peak)" if peak else ")")
        )
    out = {
        "benchmark": "add_rmsnorm",
        "dtype": args.dtype,
        "peak_gb_s": peak,
        "env": collect_env(),
        "rows": rows,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
