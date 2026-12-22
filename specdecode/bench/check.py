"""Performance regression check (run on the GPU before merging performance changes).

    python -m specdecode.bench.check --model models/Qwen3-1.7B                  # compare to baseline
    python -m specdecode.bench.check --model models/Qwen3-1.7B --update-baseline

Runs a fixed small workload and compares with ``bench_results/baseline.json``:
fails (exit 1) if throughput drops, or p95 TTFT / per-token ITL rises, by more than
--tolerance (5%). Demonstrate it catches a slowdown with
``SPECDECODE_INJECT_SLEEP_MS=5 python -m specdecode.bench.check ...``.
Attach its output to the pull request.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from specdecode.engine import LLM

from .common import add_common_args, device_of, get_requests, write_result
from .env import collect_env
from .offline import bench_specdecode

DEFAULT_BASELINE = os.path.join("bench_results", "baseline.json")


def measure(args) -> dict:
    llm = LLM(
        args.model,
        args.draft,
        dtype=args.dtype,
        device=device_of(args),
        num_blocks=args.num_blocks,
        max_num_seqs=max(args.batch_sizes),
        seed=args.seed,
    )
    reqs = get_requests(args, llm.tokenizer if args.prompts else None, speculative=False)
    out = {}
    for b in args.batch_sizes:
        r = bench_specdecode(llm, reqs, b, args)
        out[str(b)] = {
            "tok_s_p50": r["tok_s"]["p50"],
            "ttft_p95": r["ttft_s"]["p95"],
            "itl_p95": r["itl_s"]["p95"],
        }
    return out


def compare(current: dict, baseline: dict, tol: float) -> list[str]:
    failures = []
    for b, base in baseline.items():
        cur = current.get(b)
        if cur is None:
            failures.append(f"batch {b}: missing from current run")
            continue
        if cur["tok_s_p50"] < base["tok_s_p50"] * (1 - tol):
            failures.append(
                f"batch {b}: throughput {cur['tok_s_p50']:.1f} < baseline {base['tok_s_p50']:.1f} "
                f"(-{100 * (1 - cur['tok_s_p50'] / base['tok_s_p50']):.1f}%)"
            )
        for k in ("ttft_p95", "itl_p95"):
            if base.get(k) and cur[k] > base[k] * (1 + tol):
                failures.append(
                    f"batch {b}: {k} {cur[k] * 1e3:.2f} ms > baseline {base[k] * 1e3:.2f} ms "
                    f"(+{100 * (cur[k] / base[k] - 1):.1f}%)"
                )
    return failures


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    # A regression gate compares the engine with ITSELF, so it wants a fixed, repeatable workload:
    # fixed-length outputs on a synthetic prompt set are right here (never for speculative claims).
    ap.set_defaults(synthetic="16:128:64", max_tokens=64, ignore_eos=True, allow_synthetic=True, runs=5)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--num-blocks", type=int, default=None)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args(argv)

    current = measure(args)
    if args.update_baseline or not os.path.exists(args.baseline):
        os.makedirs(os.path.dirname(args.baseline) or ".", exist_ok=True)
        with open(args.baseline, "w") as f:
            json.dump({"metrics": current, "env": collect_env(), "config": vars(args)}, f, indent=2)
        print(f"baseline written to {args.baseline}: {current}")
        return 0
    with open(args.baseline) as f:
        base = json.load(f)
    if base["env"].get("gpu") != collect_env().get("gpu"):
        print(f"WARNING: baseline GPU {base['env'].get('gpu')!r} != this GPU; comparison is not meaningful")
    failures = compare(current, base["metrics"], args.tolerance)
    write_result(
        "check", args, {"current": current, "baseline": base["metrics"], "failures": failures}, args.out
    )
    for b, cur in current.items():
        ref = base["metrics"].get(b, {})
        print(f"batch {b}: {cur['tok_s_p50']:.1f} tok/s (baseline {ref.get('tok_s_p50', float('nan')):.1f})")
    if failures:
        print("PERFORMANCE REGRESSION:\n  " + "\n  ".join(failures))
        return 1
    print("OK: within tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
