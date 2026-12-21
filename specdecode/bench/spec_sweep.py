"""Where does speculation stop paying off? Speed-up vs batch size, for several gamma.

    python -m specdecode.bench.spec_sweep --model models/Qwen3-1.7B --draft models/Qwen3-0.6B \
        --prompts data/bench_prompts.jsonl --gammas 2 4 6 8 --batch-sizes 1 2 4 8 16 32 64

For every (gamma, batch): tokens/s with speculation / tokens/s without, plus the
measured tokens per target pass vs the prediction (1 - a^(g+1)) / (1 - a) from the
logged per-token acceptance a. The crossover is the first batch size where the
speed-up drops below 1.
"""

from __future__ import annotations

import argparse

from specdecode.engine import LLM, load_model

from .common import add_common_args, device_of, get_requests, write_result
from .offline import bench_specdecode


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--gammas", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--num-blocks", type=int, default=None)
    args = ap.parse_args(argv)
    if not args.draft:
        ap.error("--draft is required")
    dev = device_of(args)
    from specdecode.engine.llm import _resolve_dtype

    dt = _resolve_dtype(args.dtype)
    target = load_model(args.model, dt, dev)
    draft = load_model(args.draft, dt, dev)
    max_b = max(args.batch_sizes)

    base_llm = LLM(
        target, dtype=dt, device=dev, num_blocks=args.num_blocks, max_num_seqs=max_b, seed=args.seed
    )
    base_llm.model_path = args.model
    reqs = get_requests(args, base_llm.tokenizer if args.prompts else None)
    baseline = {}
    for b in args.batch_sizes:
        baseline[str(b)] = bench_specdecode(base_llm, reqs, b, args)
        print(f"no-spec  batch={b:3d}  {baseline[str(b)]['tok_s']['p50']:9.1f} tok/s")
    del base_llm

    sweep = {}
    for g in args.gammas:
        sweep[str(g)] = {}
        for b in args.batch_sizes:
            llm = LLM(
                target,
                draft,
                dtype=dt,
                device=dev,
                num_blocks=args.num_blocks,
                max_num_seqs=max_b,
                num_speculative_tokens=g,
                seed=args.seed,
            )
            r = bench_specdecode(llm, reqs, b, args)
            st = r["engine_stats"]["speculative"]
            r["speedup"] = r["tok_s"]["p50"] / baseline[str(b)]["tok_s"]["p50"]
            sweep[str(g)][str(b)] = r
            print(
                f"gamma={g} batch={b:3d}  {r['tok_s']['p50']:9.1f} tok/s  speed-up {r['speedup']:.2f}x  "
                f"alpha {st['alpha']:.3f}  tokens/pass measured {st['measured_tokens_per_step']:.2f} "
                f"vs predicted {st['predicted_tokens_per_step']:.2f}"
            )
            del llm
        cross = next((int(b) for b, r in sweep[str(g)].items() if r["speedup"] < 1.0), None)
        sweep[str(g)]["crossover_batch"] = cross
        print(f"gamma={g}: speculation stops paying off at batch {cross}")
    return write_result("spec_sweep", args, {"baseline": baseline, "sweep": sweep}, args.out)


if __name__ == "__main__":
    main()
