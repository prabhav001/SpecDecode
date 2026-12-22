"""Shared benchmark plumbing: workload loading, timing, stats, result files.

Rules (fixed before any numbers were seen):
  * a fixed set of REAL prompts with recorded lengths. Random-token prompts are refused
    for speculative runs: they skew acceptance (SPEED-Bench measured ~23% overestimated
    throughput). ``--allow-synthetic`` exists for smoke tests only.
  * outputs stop naturally at EOS; ``--max-tokens`` is only a cap. Forcing fixed lengths
    (``--ignore-eos``) makes the model continue past its natural end, where it tends to
    repeat itself, which is easy to predict and inflates speculative acceptance.
    Engines are compared by token throughput (generated tokens / s), which is robust to
    different output lengths.
  * latency per token is TPOT and per-token ITL (an emission's gap spread over the tokens
    it delivered); raw gaps between speculative emissions are reported separately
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
    ap.add_argument("--prompts", default=None, help="JSONL prompt set (real prompts; see workloads.py)")
    ap.add_argument(
        "--synthetic", default="64:128:128", help="N:input_len:max_tokens, only with --allow-synthetic"
    )
    ap.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="permit random-token prompts (smoke tests / engine-only timing; never for speculative claims)",
    )
    ap.add_argument(
        "--max-tokens",
        "--output-len",
        dest="max_tokens",
        type=int,
        default=256,
        help="cap on generated tokens per request; requests stop naturally at EOS",
    )
    ap.add_argument(
        "--ignore-eos",
        action="store_true",
        help="force exactly --max-tokens tokens (inflates speculative acceptance; engine-only tests)",
    )
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out", default=None, help="result JSON path (default: bench_results/<name>_<time>.json)"
    )
    ap.add_argument("--tag", default="", help="free-form label stored in the result")


def device_of(args) -> str:
    return args.device or ("cuda" if torch.cuda.is_available() else "cpu")


class SyntheticWorkloadError(SystemExit):
    pass


def get_requests(args, tokenizer=None, *, speculative: bool | None = None) -> list[Request]:
    """Real prompts from --prompts, or random tokens if explicitly allowed.

    ``speculative`` defaults to "a draft is configured". Speculative runs refuse synthetic
    prompts unless --allow-synthetic is given; any synthetic run prints a warning and is
    labelled ``workload: synthetic`` in its result JSON.
    """
    if args.prompts:
        args.workload = args.prompts
        return load_requests(args.prompts, tokenizer, max_tokens_cap=args.max_tokens)
    if speculative is None:
        speculative = bool(getattr(args, "draft", None))
    allowed = getattr(args, "allow_synthetic", False)
    if speculative and not allowed:
        raise SyntheticWorkloadError(
            "speculative benchmark without --prompts: random-token prompts skew acceptance and "
            "overstate speed-ups. Build real prompts (python -m specdecode.bench.workloads build ...) "
            "or pass --allow-synthetic for a smoke test."
        )
    if not allowed:
        print("WARNING: no --prompts given; using random-token prompts (engine timing only)")
    args.workload = "synthetic"
    n, i, _ = (int(x) for x in args.synthetic.split(":"))
    from specdecode.engine.config import ModelConfig

    vocab = ModelConfig.from_pretrained(args.model).vocab_size
    return synthetic_requests(n, i, args.max_tokens, min(vocab, 30000), seed=args.seed)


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
        "workload": getattr(args, "workload", None),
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
