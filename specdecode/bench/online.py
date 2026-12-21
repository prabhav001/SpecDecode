"""Online benchmark: Poisson arrivals through the HTTP API.

Start a server first (ours, the naive HF baseline, or vLLM), then:

    python -m specdecode.bench.online --base-url http://127.0.0.1:8000 --label specdecode \
        --prompts data/bench_prompts.jsonl --tokenizer models/Qwen3-1.7B --rates 1 2 4 8

Each request is sent pre-tokenised to /v1/completions (identical token prompts for
every server) with stream=true and ignore_eos, so output lengths match. Reports
TTFT, inter-token latency (p50/p95), throughput and goodput (requests/s meeting
the SLO: TTFT <= --slo-ttft and mean ITL <= --slo-itl).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import httpx

from .common import summary, write_result
from .workloads import load_requests, synthetic_requests


async def one_request(client: httpx.AsyncClient, url: str, model: str, prompt_ids, max_tokens: int) -> dict:
    body = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
        "min_tokens": max_tokens,
    }
    t0 = time.perf_counter()
    times, n_tokens, err = [], 0, None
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
                if ch["choices"] and ch["choices"][0].get("text"):
                    times.append(time.perf_counter())
    except httpx.HTTPError as e:
        err = repr(e)
    end = time.perf_counter()
    itl = [b - a for a, b in zip(times, times[1:])]
    return {
        "start": t0,
        "ttft": (times[0] - t0) if times else None,
        "e2e": end - t0,
        "itl": itl,
        "mean_itl": (sum(itl) / len(itl)) if itl else None,
        "chunks": len(times),
        "output_tokens": n_tokens,
        "error": err,
    }


async def run_rate(url, model, reqs, rate: float, duration_reqs: int, seed: int, timeout: float) -> dict:
    rng = random.Random(seed)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        tasks = []
        t_start = time.perf_counter()
        for i in range(duration_reqs):
            r = reqs[i % len(reqs)]
            tasks.append(asyncio.create_task(one_request(client, url, model, r.prompt_ids, r.max_tokens)))
            await asyncio.sleep(rng.expovariate(rate))
        results = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t_start
    return {"results": results, "wall_s": wall}


def analyse(raw: dict, slo_ttft: float, slo_itl: float) -> dict:
    ok = [r for r in raw["results"] if not r.get("error")]
    wall = raw["wall_s"]
    good = [
        r for r in ok if r["ttft"] is not None and r["ttft"] <= slo_ttft and (r["mean_itl"] or 0) <= slo_itl
    ]
    return {
        "completed": len(ok),
        "errors": len(raw["results"]) - len(ok),
        "throughput_tok_s": sum(r["output_tokens"] for r in ok) / wall,
        "request_throughput": len(ok) / wall,
        "goodput_req_s": len(good) / wall,
        "ttft_s": summary([r["ttft"] for r in ok]),
        "itl_s": summary([x for r in ok for x in r["itl"]]),
        "e2e_s": summary([r["e2e"] for r in ok]),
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
    ap.add_argument("--synthetic", default="64:128:128")
    ap.add_argument("--vocab", type=int, default=30000)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--rates", type=float, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--num-requests", type=int, default=100)
    ap.add_argument("--slo-ttft", type=float, default=1.0)
    ap.add_argument("--slo-itl", type=float, default=0.1)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.prompts:
        from transformers import AutoTokenizer

        reqs = load_requests(
            args.prompts, AutoTokenizer.from_pretrained(args.tokenizer), fixed_output_len=args.output_len
        )
    else:
        n, i, o = (int(x) for x in args.synthetic.split(":"))
        reqs = synthetic_requests(n, i, args.output_len or o, args.vocab, seed=args.seed)
    model = args.model or httpx.get(args.base_url + "/v1/models").json()["data"][0]["id"]
    url = args.base_url + "/v1/completions"

    # warm-up
    asyncio.run(run_rate(url, model, reqs, 100.0, 2, args.seed, args.timeout))
    by_rate, raw_all = {}, {}
    for rate in args.rates:
        raw = asyncio.run(run_rate(url, model, reqs, rate, args.num_requests, args.seed, args.timeout))
        by_rate[str(rate)] = analyse(raw, args.slo_ttft, args.slo_itl)
        raw_all[str(rate)] = raw["results"]
        a = by_rate[str(rate)]
        print(
            f"[{args.label}] rate {rate:5.1f}/s  TTFT p50 {a['ttft_s'].get('p50', 0) * 1e3:7.1f} ms "
            f"p95 {a['ttft_s'].get('p95', 0) * 1e3:7.1f} ms  "
            f"ITL p50 {a['itl_s'].get('p50', 0) * 1e3:6.1f} ms  "
            f"goodput {a['goodput_req_s']:.2f} req/s  errors {a['errors']}"
        )
    return write_result(
        f"online_{args.label}", args, {"label": args.label, "by_rate": by_rate, "raw": raw_all}, args.out
    )


if __name__ == "__main__":
    main()
