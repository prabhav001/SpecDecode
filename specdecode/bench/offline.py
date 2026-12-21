"""Offline throughput: all prompts of a batch submitted at once.

    python -m specdecode.bench.offline --model models/Qwen3-1.7B --prompts data/bench_prompts.jsonl \
        --batch-sizes 1 8 32 --engines specdecode hf

For batch size b, one run = b requests submitted together, each generating exactly
--output-len tokens. Reports tokens/s (p50/p95 over --runs) and, for our engine,
per-request TTFT and inter-token latency.
"""

from __future__ import annotations

import argparse

import torch

from specdecode.engine import LLM, SamplingParams

from .common import add_common_args, device_of, get_requests, summary, timed, write_result


def bench_specdecode(llm: LLM, reqs, batch: int, args) -> dict:
    llm.scheduler.max_num_seqs = batch
    params = SamplingParams(temperature=args.temperature, max_tokens=args.output_len, ignore_eos=True)
    sub = reqs[:batch]
    for _ in range(args.warmup):
        llm.generate([r.prompt_ids for r in sub], params, decode=False)
    runs, ttft, itl, tpot = [], [], [], []
    for _ in range(args.runs):
        llm.block_manager.reset_prefix_cache()  # no cross-run prefix hits inflating numbers
        with timed() as t:
            outs = llm.generate([r.prompt_ids for r in sub], params, decode=False)
        toks = sum(len(o.token_ids) for o in outs)
        runs.append({"seconds": t["s"], "tokens": toks, "tok_s": toks / t["s"]})
        for o in outs:
            ttft.append(o.metrics["ttft"])
            itl.extend(o.metrics["itl"])
            tpot.append(o.metrics["tpot"])
    res = {
        "runs": runs,
        "tok_s": summary([r["tok_s"] for r in runs]),
        "ttft_s": summary(ttft),
        "itl_s": summary(itl),
        "tpot_s": summary(tpot),
        "engine_stats": llm.stats(),
    }
    return res


@torch.inference_mode()
def bench_hf(model, reqs, batch: int, args) -> dict:
    """Hugging Face generate, same model and dtype, left-padded batch."""
    dev = next(model.parameters()).device
    sub = reqs[:batch]
    L = max(len(r.prompt_ids) for r in sub)
    ids = torch.zeros(len(sub), L, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, r in enumerate(sub):
        ids[i, L - len(r.prompt_ids) :] = torch.tensor(r.prompt_ids)
        mask[i, L - len(r.prompt_ids) :] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    kw = dict(
        attention_mask=mask,
        max_new_tokens=args.output_len,
        min_new_tokens=args.output_len,
        do_sample=args.temperature > 0,
        pad_token_id=0,
    )
    if args.temperature > 0:
        kw["temperature"] = args.temperature
        kw["top_p"] = 1.0
        kw["top_k"] = 0
    for _ in range(args.warmup):
        model.generate(ids, **kw)
    runs = []
    for _ in range(args.runs):
        with timed() as t:
            out = model.generate(ids, **kw)
        toks = (out.shape[1] - L) * len(sub)
        runs.append({"seconds": t["s"], "tokens": toks, "tok_s": toks / t["s"]})
    return {"runs": runs, "tok_s": summary([r["tok_s"] for r in runs])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--engines", nargs="+", default=["specdecode", "hf"], choices=["specdecode", "hf"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--num-speculative-tokens", type=int, default=4)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--triton-rmsnorm", action="store_true")
    ap.add_argument("--num-blocks", type=int, default=None)
    args = ap.parse_args(argv)

    dev = device_of(args)
    results = {}
    if "specdecode" in args.engines:
        if args.triton_rmsnorm:
            from specdecode.kernels.rmsnorm import enable_triton_rmsnorm

            enable_triton_rmsnorm()
        llm = LLM(
            args.model,
            args.draft,
            dtype=args.dtype,
            device=dev,
            num_blocks=args.num_blocks,
            num_speculative_tokens=args.num_speculative_tokens,
            max_num_seqs=max(args.batch_sizes),
            enable_prefix_caching=not args.no_prefix_caching,
            seed=args.seed,
        )
        reqs = get_requests(args, llm.tokenizer if args.prompts else None)
        results["specdecode"] = {}
        for b in args.batch_sizes:
            r = bench_specdecode(llm, reqs, b, args)
            results["specdecode"][str(b)] = r
            print(
                f"specdecode batch={b:3d}  {r['tok_s']['p50']:9.1f} tok/s (p50)  "
                f"TTFT p50 {r['ttft_s'].get('p50', 0) * 1e3:7.1f} ms  "
                f"ITL p50 {r['itl_s'].get('p50', 0) * 1e3:6.2f} ms"
            )
        del llm
    if "hf" in args.engines:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
        tok = AutoTokenizer.from_pretrained(args.model) if args.prompts else None
        reqs = get_requests(args, tok)
        results["hf"] = {}
        for b in args.batch_sizes:
            r = bench_hf(hf, reqs, b, args)
            results["hf"][str(b)] = r
            print(f"hf         batch={b:3d}  {r['tok_s']['p50']:9.1f} tok/s (p50)")
        del hf
    if "specdecode" in results and "hf" in results:
        results["speedup_vs_hf"] = {
            b: results["specdecode"][b]["tok_s"]["p50"] / results["hf"][b]["tok_s"]["p50"]
            for b in results["hf"]
        }
        print("speed-up vs HF:", {b: round(v, 2) for b, v in results["speedup_vs_hf"].items()})
    return write_result("offline", args, {"results": results}, args.out)


if __name__ == "__main__":
    main()
