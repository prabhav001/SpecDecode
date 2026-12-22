"""Perplexity and decode speed for FP16/BF16, INT8 and INT4 weights.

    python -m specdecode.quant.eval --model models/Qwen3-1.7B --schemes bf16 int8 int4 \
        --out bench_results/quant.json

Perplexity: WikiText-2 test (needs ``pip install datasets`` and network the first
time) or ``--text-file`` with any held-out text, in non-overlapping windows.
Speed: engine decode tokens/s at batch 1 and 32 (dequant in PyTorch = slow;
see the note in quantize.py).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

from specdecode.bench.env import collect_env
from specdecode.engine import LLM, SamplingParams, load_model
from specdecode.quant.quantize import quantize_model, weight_bytes


def load_text(text_file: str | None) -> str:
    if text_file:
        with open(text_file) as f:
            return f.read()
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


@torch.inference_mode()
def perplexity(model, ids: torch.Tensor, window: int = 1024, max_windows: int | None = None) -> float:
    dev = next(model.parameters()).device
    nll, count = 0.0, 0
    starts = list(range(0, ids.numel() - 1, window))
    if max_windows:
        starts = starts[:max_windows]
    for s in starts:
        chunk = ids[s : s + window + 1].to(dev)
        if chunk.numel() < 2:
            break
        logits = model(chunk[None, :-1])[0].float()
        nll += F.cross_entropy(logits, chunk[1:], reduction="sum").item()
        count += chunk.numel() - 1
    return math.exp(nll / count)


def decode_speed(model, batch: int, prompt_len: int = 128, out_len: int = 128, runs: int = 3) -> float:
    llm = LLM(model, dtype=next(model.parameters()).dtype, max_num_seqs=batch)
    prompt = list(range(1000, 1000 + prompt_len))
    # no speculation here: fixed lengths and a synthetic prompt are fine for dense decode speed
    params = SamplingParams(temperature=0, max_tokens=out_len, ignore_eos=True)
    llm.generate([prompt] * batch, SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))  # warm-up
    best = []
    for _ in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        llm.generate([[*prompt, i] for i in range(batch)], params, decode=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        best.append(batch * out_len / (time.perf_counter() - t))
    best.sort()
    return best[len(best) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--schemes", nargs="+", default=["bf16", "int8", "int4"])
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--out", default="bench_results/quant.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = torch.tensor(tok(load_text(args.text_file))["input_ids"])
    rows = []
    for scheme in args.schemes:
        model = load_model(args.model, torch.bfloat16 if scheme != "fp16" else torch.float16)
        quantize_model(model, scheme)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        row = {
            "scheme": scheme,
            "weight_gb": weight_bytes(model) / 2**30,
            "ppl": perplexity(model, ids, args.window, args.max_windows),
        }
        for b in args.batches:
            row[f"tok_s_batch{b}"] = decode_speed(model, b)
        print(row)
        rows.append(row)
        del model
    with open(args.out, "w") as f:
        json.dump(
            {"benchmark": "quantization", "model": args.model, "env": collect_env(), "rows": rows},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
