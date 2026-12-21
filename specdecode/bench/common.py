"""Shared benchmark plumbing: workload loading, timing, stats, result files.

Rules (fixed before any numbers were seen):
  * a fixed prompt set with recorded input/output lengths; outputs use ignore_eos
    with a fixed length so every engine generates the same number of tokens
  * warm-up runs before timing; torch.cuda.synchronize() around timed regions
  * p50 and p95 over >= 5 runs, never the best run
  * every run writes ONE JSON: config, hardware, versions, git commit, raw timings
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager

import numpy as np
import torch

from .env import collect_env
from .workloads import Request, load_requests, synthetic_requests

RESULTS_DIR = os.environ.get("SPECDECODE_RESULTS", "bench_results")


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--prompts", default=None, help="JSONL prompt set (default: synthetic)")
    ap.add_argument(
        "--synthetic", default="64:128:128", help="N:input_len:output_len when --prompts is not set"
    )
    ap.add_argument("--output-len", type=int, default=128, help="fixed output length (ignore_eos)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out", default=None, help="result JSON path (default: bench_results/<name>_<time>.json)"
    )
    ap.add_argument("--tag", default="", help="free-form label stored in the result")


def device_of(args) -> str:
    return args.device or ("cuda" if torch.cuda.is_available() else "cpu")


def get_requests(args, tokenizer=None) -> list[Request]:
    if args.prompts:
        return load_requests(args.prompts, tokenizer, fixed_output_len=args.output_len)
    n, i, o = (int(x) for x in args.synthetic.split(":"))
    from specdecode.engine.config import ModelConfig

    vocab = ModelConfig.from_pretrained(args.model).vocab_size
    return synthetic_requests(n, i, o, min(vocab, 30000), seed=args.seed)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def timed():
    sync()
    box = {}
    t = time.perf_counter()
    yield box
    sync()
    box["s"] = time.perf_counter() - t


def summary(xs) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, dtype=float)
    return {
        "n": len(xs),
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def write_result(name: str, args, data: dict, path: str | None = None) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = path or os.path.join(RESULTS_DIR, f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    out = {
        "benchmark": name,
        "config": {k: v for k, v in vars(args).items()},
        "env": collect_env(),
        "timestamp": time.time(),
        **data,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    return path
