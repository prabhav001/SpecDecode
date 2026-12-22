"""Online benchmark: Poisson arrivals through the HTTP API.

Start a server first (ours, the naive HF baseline, or vLLM), then:

    python -m specdecode.bench.online --base-url http://127.0.0.1:8000 --label specdecode \
        --prompts data/bench_prompts.jsonl --tokenizer models/Qwen3-1.7B --rates 1 2 4 8

Each request is sent pre-tokenised to /v1/completions (identical token prompts for
every server), streamed, and stops naturally at EOS (``--max-tokens`` is only a cap).

Latency metrics are defined so speculative and plain servers are comparable:
  * TTFT: request sent -> first streamed text.
  * TPOT: (last token time - first token time) / (output tokens - 1), using the token
    count the server reports in ``usage`` (``stream_options.include_usage``). A
    speculative server streams several tokens per chunk, so the raw gaps between
    chunks are NOT per-token latencies; they are kept separately as ``emission_gap_s``.
  * goodput: requests/s with TTFT <= --slo-ttft AND TPOT <= --slo-tpot.

Speculative decoding must be benchmarked on real prompts (random tokens skew acceptance;
SPEED-Bench measured a ~23% throughput overestimate), so synthetic prompts need
``--allow-synthetic``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time

import httpx

from .common import summary, write_result
from .workloads import load_requests, synthetic_requests


async def one_request(
    client: httpx.AsyncClient, url: str, model: str, prompt_ids, max_tokens: int, ignore_eos: bool = False
) -> dict:
    body = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},  # vLLM only reports usage when asked
    }
    if ignore_eos:
        body.update(ignore_eos=True, min_tokens=max_tokens)
    t0 = time.perf_counter()
    times, n_tokens, err = [], None, None
    try:
        async with client.stream("POST", url, json=body) as resp:
            if resp.status_code != 200:
                return {"error": f"HTTP {resp.status_code}", "start": t0}
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ch = json.loads(line[6:])
                if ch.get("usage"):
                    n_tokens = ch["usage"]["completion_tokens"]
                if ch.get("choices") and ch["choices"][0].get("text"):
                    times.append(time.perf_counter())
    except httpx.HTTPError as e:
        err = repr(e)
    end = time.perf_counter()
    return request_record(t0, end, times, n_tokens, err)


def request_record(t0: float, end: float, chunk_times: list[float], n_tokens: int | None, err=None) -> dict:
    estimated = n_tokens is None
    if estimated:  # server sent no usage: fall back to one token per chunk (flagged)
        n_tokens = len(chunk_times)
    tpot = None
    if chunk_times and n_tokens > 1:
        tpot = (chunk_times[-1] - chunk_times[0]) / (n_tokens - 1)
    gaps = [b - a for a, b in zip(chunk_times, chunk_times[1:])]
    return {
        "start": t0,
        "ttft": (chunk_times[0] - t0) if chunk_times else None,
        "e2e": end - t0,
        "tpot": tpot,
        "emission_gaps": gaps,
        "chunks": len(chunk_times),
        "output_tokens": n_tokens,
        "tokens_estimated": estimated,
        "error": err,
    }


async def run_rate(
    url, model, reqs, rate: float, n_requests: int, seed: int, timeout: float, ignore_eos: bool = False
) -> dict:
    rng = random.Random(seed)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        tasks = []
        t_start = time.perf_counter()
        for i in range(n_requests):
            r = reqs[i % len(reqs)]
            tasks.append(
                asyncio.create_task(one_request(client, url, model, r.prompt_ids, r.max_tokens, ignore_eos))
            )
            await asyncio.sleep(rng.expovariate(rate))
        results = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t_start
    return {"results": results, "wall_s": wall}


def analyse(raw: dict, slo_ttft: float, slo_tpot: float) -> dict:
    ok = [r for r in raw["results"] if not r.get("error")]
    wall = raw["wall_s"]
    good = [
        r
        for r in ok
        if r["ttft"] is not None and r["ttft"] <= slo_ttft and (r["tpot"] is None or r["tpot"] <= slo_tpot)
    ]
    return {
        "completed": len(ok),
        "errors": len(raw["results"]) - len(ok),
        "tokens_estimated": sum(1 for r in ok if r.get("tokens_estimated")),
        "throughput_tok_s": sum(r["output_tokens"] for r in ok) / wall,
        "request_throughput": len(ok) / wall,
        "goodput_req_s": len(good) / wall,
        "ttft_s": summary([r["ttft"] for r in ok]),
        "tpot_s": summary([r["tpot"] for r in ok]),
        "emission_gap_s": summary([x for r in ok for x in r["emission_gaps"]]),
        "e2e_s": summary([r["e2e"] for r in ok]),
        "mean_output_tokens": (sum(r["output_tokens"] for r in ok) / len(ok)) if ok else 0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument(
        "--model", default=None, help="model name sent in requests (default: first of /v1/models)"
    )
    ap.add_argument("--label", default="specdecode")
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer path, needed with --prompts")
    ap.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="permit random-token prompts (skew speculative acceptance; smoke tests only)",
    )
    ap.add_argument("--synthetic", default="64:128:128")
    ap.add_argument("--vocab", type=int, default=30000)
    ap.add_argument(
        "--max-tokens",
        "--output-len",
        dest="max_tokens",
        type=int,
        default=256,
        help="cap on generated tokens; requests stop naturally at EOS",
    )
    ap.add_argument(
        "--ignore-eos",
        action="store_true",
        help="force fixed-length outputs (inflates speculative acceptance; engine-only tests)",
    )
    ap.add_argument("--rates", type=float, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--num-requests", type=int, default=100)
    ap.add_argument("--slo-ttft", type=float, default=1.0)
    ap.add_argument("--slo-tpot", "--slo-itl", dest="slo_tpot", type=float, default=0.1)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.prompts:
        from transformers import AutoTokenizer

        reqs = load_requests(
            args.prompts, AutoTokenizer.from_pretrained(args.tokenizer), max_tokens_cap=args.max_tokens
        )
        workload = args.prompts
    else:
        if not args.allow_synthetic:
            sys.exit(
                "online: pass --prompts (real prompts). Random-token prompts skew speculative "
                "acceptance; use --allow-synthetic only for smoke tests."
            )
        n, i, _ = (int(x) for x in args.synthetic.split(":"))
        reqs = synthetic_requests(n, i, args.max_tokens, args.vocab, seed=args.seed)
        workload = "synthetic"
    model = args.model or httpx.get(args.base_url + "/v1/models").json()["data"][0]["id"]
    url = args.base_url + "/v1/completions"

    asyncio.run(run_rate(url, model, reqs, 100.0, 2, args.seed, args.timeout, args.ignore_eos))  # warm-up
    by_rate, raw_all = {}, {}
    for rate in args.rates:
        raw = asyncio.run(
            run_rate(url, model, reqs, rate, args.num_requests, args.seed, args.timeout, args.ignore_eos)
        )
        by_rate[str(rate)] = analyse(raw, args.slo_ttft, args.slo_tpot)
        raw_all[str(rate)] = raw["results"]
        a = by_rate[str(rate)]
        print(
            f"[{args.label}] rate {rate:5.1f}/s  TTFT p50 {a['ttft_s'].get('p50', 0) * 1e3:7.1f} ms "
            f"p95 {a['ttft_s'].get('p95', 0) * 1e3:7.1f} ms  "
            f"TPOT p50 {a['tpot_s'].get('p50', 0) * 1e3:6.1f} ms  "
            f"goodput {a['goodput_req_s']:.2f} req/s  errors {a['errors']}"
        )
        if a["tokens_estimated"]:
            print(f"  WARNING: {a['tokens_estimated']} responses had no usage; TPOT assumes 1 token/chunk")
    return write_result(
        f"online_{args.label}",
        args,
        {"label": args.label, "workload": workload, "by_rate": by_rate, "raw": raw_all},
        args.out,
    )


if __name__ == "__main__":
    main()
