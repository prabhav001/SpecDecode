"""Record the environment every benchmark ran in: GPU, driver, CUDA, versions, git commit."""

from __future__ import annotations

import os
import platform
import subprocess
import sys

import torch

# Peak DRAM bandwidth in GB/s, from vendor spec sheets (used for "% of peak" only).
# Laptop parts vary by OEM configuration; pass --peak-gbs to override.
PEAK_BANDWIDTH_GBS = {
    "RTX 5090": 1792,
    "RTX 4090": 1008,
    "RTX 4080": 717,
    "RTX 4070": 504,
    "RTX 4060 Ti": 288,
    "RTX 4060 Laptop": 256,
    "RTX 4060": 272,
    "RTX 3090": 936,
    "A100-SXM4-80GB": 2039,
    "A100": 1555,
    "H100": 3350,
    "L4": 300,
    "T4": 320,
    "A10G": 600,
}


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def git_commit() -> dict:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sha = _run(["git", "-C", root, "rev-parse", "HEAD"])
    dirty = _run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"])
    return {"commit": sha, "dirty": bool(dirty)}


def gpu_peak_bandwidth_gbs(name: str | None = None) -> float | None:
    if name is None:
        if not torch.cuda.is_available():
            return None
        name = torch.cuda.get_device_name()
    for key in sorted(PEAK_BANDWIDTH_GBS, key=len, reverse=True):
        if key in name:
            return float(PEAK_BANDWIDTH_GBS[key])
    return None


def collect_env() -> dict:
    def ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": ver("transformers"),
        "triton": ver("triton"),
        "git": git_commit(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env.update(
            gpu=torch.cuda.get_device_name(0),
            gpu_memory_gb=round(props.total_memory / 2**30, 2),
            compute_capability=f"{props.major}.{props.minor}",
            driver=_run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
            gpu_clocks=_run(
                [
                    "nvidia-smi",
                    "--query-gpu=clocks.sm,clocks.max.sm,power.limit,temperature.gpu",
                    "--format=csv,noheader",
                ]
            ),
            peak_bandwidth_gbs=gpu_peak_bandwidth_gbs(),
        )
    else:
        env["gpu"] = None
    return env
