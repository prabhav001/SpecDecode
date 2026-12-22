"""Fill the Step 3 table: alpha, tokens per target pass, speed-up at batch 1 and 32, per draft.

    python -m specdecode.draft_training.eval_acceptance --target models/Qwen3-1.7B \
        --drafts models/Qwen3-0.6B checkpoints/qwen3-0.6b-distilled \
        --prompts data/bench_prompts.jsonl --gamma 4 --out bench_results/drafts.json

alpha is also reported per prompt category (code / chat / math).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from specdecode.bench.env import collect_env
from specdecode.bench.workloads import load_requests
from specdecode.engine import LLM, SamplingParams, load_model


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run(llm: LLM, reqs, temperature: float, batch: int, ignore_eos: bool = False) -> tuple[float, int]:
    """Returns (seconds, generated tokens) for the requests at max batch size ``batch``."""
    llm.scheduler.max_num_seqs = batch
    _sync()
    t = time.perf_counter()
    outs = llm.generate(
        [r.prompt_ids for r in reqs],
        [
            SamplingParams(temperature=temperature, max_tokens=r.max_tokens, ignore_eos=ignore_eos)
            for r in reqs
        ],
        decode=False,
    )
    _sync()
    return time.perf_counter() - t, sum(len(o.token_ids) for o in outs)


def acceptance_by_category(target, draft, reqs, gamma, temperature, ignore_eos=False, **kw) -> dict:
    """alpha per category. Natural stopping: forcing tokens past EOS makes the target repeat
    itself, which the draft predicts easily, so acceptance would be overstated."""
    cats = sorted({r.category for r in reqs})
    out = {}
    for c in cats + ["all"]:
        sub = [r for r in reqs if c == "all" or r.category == c]
        llm = LLM(target, draft, num_speculative_tokens=gamma, **kw)
        llm.generate(
            [r.prompt_ids for r in sub],
            [
                SamplingParams(temperature=temperature, max_tokens=r.max_tokens, ignore_eos=ignore_eos)
                for r in sub
            ],
            decode=False,
        )
        out[c] = {"n": len(sub), **llm.spec.stats()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--drafts", nargs="+", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument(
        "--max-tokens",
        "--output-len",
        dest="max_tokens",
        type=int,
        default=256,
        help="cap per request; generation stops naturally at EOS",
    )
    ap.add_argument("--ignore-eos", action="store_true", help="force fixed lengths (overstates alpha)")
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--speed-requests", type=int, default=32)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--out", default="bench_results/drafts.json")
    args = ap.parse_args()

    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    target = load_model(args.target, dt, "cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target)
    reqs = load_requests(args.prompts, tok, limit=args.limit, max_tokens_cap=args.max_tokens)

    # baseline (no speculation) speed per batch size
    base = {}
    for b in args.batches:
        sub = reqs[: max(b, args.speed_requests)]
        llm = LLM(target, dtype=dt)
        run(llm, sub[:b], args.temperature, b, args.ignore_eos)  # warm-up
        secs, toks = run(llm, sub, args.temperature, b, args.ignore_eos)
        base[b] = toks / secs

    rows = []
    for dpath in args.drafts:
        draft = load_model(dpath, dt, target.lm_head.weight.device)
        acc = acceptance_by_category(
            target, draft, reqs, args.gamma, args.temperature, args.ignore_eos, dtype=dt
        )
        row = {
            "draft": dpath,
            "alpha": acc["all"]["alpha"],
            "tokens_per_pass": acc["all"]["measured_tokens_per_step"],
            "predicted_tokens_per_pass": acc["all"]["predicted_tokens_per_step"],
            "alpha_by_category": {c: v["alpha"] for c, v in acc.items()},
        }
        for b in args.batches:
            sub = reqs[: max(b, args.speed_requests)]
            llm = LLM(target, draft, num_speculative_tokens=args.gamma, dtype=dt)
            run(llm, sub[:b], args.temperature, b, args.ignore_eos)
            secs, toks = run(llm, sub, args.temperature, b, args.ignore_eos)
            row[f"speedup_batch{b}"] = (toks / secs) / base[b]
        print(json.dumps(row, indent=1))
        rows.append(row)
        del draft

    with open(args.out, "w") as f:
        json.dump(
            {
                "benchmark": "drafts",
                "target": args.target,
                "gamma": args.gamma,
                "temperature": args.temperature,
                "baseline_tok_s": base,
                "env": collect_env(),
                "rows": rows,
            },
            f,
            indent=2,
        )
    print(f"\n| Draft | alpha | tokens/pass (g={args.gamma}) | speed-up b=1 | speed-up b=32 |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['draft']} | {r['alpha']:.3f} | {r['tokens_per_pass']:.2f} | "
            f"{r.get('speedup_batch1', float('nan')):.2f}x | {r.get('speedup_batch32', float('nan')):.2f}x |"
        )


if __name__ == "__main__":
    main()
