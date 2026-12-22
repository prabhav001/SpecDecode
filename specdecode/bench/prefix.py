"""Prefix caching: time to first token with and without, on prompts sharing a long prefix.

python -m specdecode.bench.prefix --model models/Qwen3-1.7B --prefix-len 1000 --suffix-len 32 --n 32
"""

from __future__ import annotations

import argparse

from specdecode.engine import LLM, SamplingParams

from .common import add_common_args, device_of, summary, write_result
from .workloads import synthetic_requests


def run(llm: LLM, reqs, sequential: bool) -> list[float]:
    # TTFT only: 4 forced tokens; acceptance and output length play no role here
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    ttft = []
    if sequential:  # one at a time: isolates prefill cost
        for r in reqs:
            ttft.append(llm.generate([r.prompt_ids], params, decode=False)[0].metrics["ttft"])
    else:
        ttft = [o.metrics["ttft"] for o in llm.generate([r.prompt_ids for r in reqs], params, decode=False)]
    return ttft


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--prefix-len", type=int, default=1000)
    ap.add_argument("--suffix-len", type=int, default=32)
    ap.add_argument("--n", type=int, default=32)
    args = ap.parse_args(argv)
    dev = device_of(args)
    from specdecode.engine.config import ModelConfig

    vocab = min(ModelConfig.from_pretrained(args.model).vocab_size, 30000)
    reqs = synthetic_requests(
        args.n, args.suffix_len, 4, vocab, seed=args.seed, shared_prefix=args.prefix_len
    )
    warm = synthetic_requests(2, args.suffix_len, 4, vocab, seed=args.seed + 99)
    out = {}
    for name, caching in [("no_prefix_cache", False), ("prefix_cache", True)]:
        llm = LLM(args.model, dtype=args.dtype, device=dev, enable_prefix_caching=caching)
        run(llm, warm, True)  # warm-up (different prompts: does not seed the cache)
        ttft = run(llm, reqs, sequential=True)
        out[name] = {
            "ttft_s": summary(ttft),
            "raw_ttft_s": ttft,
            "hit_rate": llm.block_manager.prefix_hit_rate,
        }
        print(
            f"{name:16s} TTFT p50 {out[name]['ttft_s']['p50'] * 1e3:8.2f} ms   hit rate "
            f"{out[name]['hit_rate']:.2%}"
        )
        del llm
    out["ttft_speedup_p50"] = out["no_prefix_cache"]["ttft_s"]["p50"] / out["prefix_cache"]["ttft_s"]["p50"]
    print(f"TTFT speed-up with prefix caching: {out['ttft_speedup_p50']:.2f}x")
    return write_result("prefix", args, out, args.out)


if __name__ == "__main__":
    main()
