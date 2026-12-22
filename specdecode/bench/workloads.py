"""Prompt sets.

Format: JSONL, one request per line, any of
    {"prompt": "...", "max_tokens": 256, "category": "chat"}
    {"messages": [{"role": "user", "content": "..."}], ...}
    {"prompt_ids": [1, 2, 3], ...}

Build the fixed benchmark set (decided once, before seeing numbers) with:

    python -m specdecode.bench.workloads build --out data/bench_prompts.jsonl --n 200 --seed 0
    python -m specdecode.bench.workloads build --out data/distill_prompts.jsonl --n 50000 --seed 1 \
        --exclude data/bench_prompts.jsonl

(needs ``pip install datasets`` and network; the default source is UltraChat-200k)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass, field


@dataclass
class Request:
    prompt_ids: list[int]
    max_tokens: int
    category: str = "chat"
    meta: dict = field(default_factory=dict)


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def encode_row(row: dict, tokenizer, chat: bool = True) -> list[int]:
    if "prompt_ids" in row:
        return list(row["prompt_ids"])
    if "messages" in row:
        msgs = row["messages"]
    else:
        msgs = [{"role": "user", "content": row["prompt"]}]
    if chat and getattr(tokenizer, "chat_template", None):
        kw = {"enable_thinking": False}  # Qwen3: keep outputs comparable, no <think> blocks
        try:
            return list(tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw))
        except TypeError:
            return list(tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
    return tokenizer.encode("\n".join(m["content"] for m in msgs))


def load_requests(
    path: str,
    tokenizer=None,
    default_max_tokens: int = 256,
    limit: int | None = None,
    max_tokens_cap: int | None = None,
) -> list[Request]:
    """``max_tokens`` per request = the row's value (or default), capped at ``max_tokens_cap``.
    It is only a cap: benchmarks stop at EOS unless they explicitly ask for ignore_eos."""
    rows = read_jsonl(path)[:limit]
    reqs = []
    for r in rows:
        ids = encode_row(r, tokenizer) if tokenizer is not None or "prompt_ids" in r else None
        if ids is None:
            raise ValueError("a tokenizer is needed for text prompts")
        mt = r.get("max_tokens", default_max_tokens)
        if max_tokens_cap is not None:
            mt = min(mt, max_tokens_cap)
        reqs.append(Request(ids, mt, r.get("category", "chat"), {k: v for k, v in r.items() if k == "id"}))
    return reqs


def synthetic_requests(
    n: int, input_len: int, output_len: int, vocab: int, seed: int = 0, shared_prefix: int = 0
) -> list[Request]:
    """Random token prompts (tiny-model tests, kernel-level benchmarks, prefix-cache workloads)."""
    rng = random.Random(seed)
    prefix = [rng.randrange(vocab) for _ in range(shared_prefix)]
    return [
        Request(prefix + [rng.randrange(vocab) for _ in range(input_len)], output_len, "synthetic")
        for _ in range(n)
    ]


def text_key(row: dict) -> str:
    text = row.get("prompt") or json.dumps(row.get("messages") or row.get("prompt_ids"))
    return hashlib.sha1(text.strip().encode()).hexdigest()


# ------------------------------------------------------------------- dataset build
CATEGORY_HINTS = {
    "code": ("python", "code", "function", "javascript", "sql", "program", "bug", "class ", "def "),
    "math": ("calculate", "solve", "equation", "integral", "probability", "math", "prove", "sum of"),
}


def guess_category(text: str) -> str:
    t = text.lower()
    for cat, hints in CATEGORY_HINTS.items():
        if any(h in t for h in hints):
            return cat
    return "chat"


def build(args) -> None:
    from datasets import load_dataset

    ds = load_dataset(args.dataset, split=args.split)
    exclude = {text_key(r) for r in read_jsonl(args.exclude)} if args.exclude else set()
    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)
    rows = []
    for i in idx:
        ex = ds[i]
        prompt = ex.get("prompt") or (ex.get("messages") or [{}])[0].get("content")
        if not prompt or not (args.min_chars <= len(prompt) <= args.max_chars):
            continue
        row = {
            "id": f"{args.dataset}:{i}",
            "prompt": prompt,
            "max_tokens": args.max_tokens,
            "category": guess_category(prompt),
        }
        if text_key(row) in exclude:
            continue
        rows.append(row)
        if len(rows) >= args.n:
            break
    write_jsonl(args.out, rows)
    cats = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print(f"wrote {len(rows)} prompts to {args.out}; categories: {cats}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--dataset", default="HuggingFaceH4/ultrachat_200k")
    b.add_argument("--split", default="test_sft")
    b.add_argument("--exclude", default=None, help="JSONL whose prompts must not appear (benchmark set)")
    b.add_argument("--max-tokens", type=int, default=256)
    b.add_argument("--min-chars", type=int, default=20)
    b.add_argument("--max-chars", type=int, default=4000)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args)


if __name__ == "__main__":
    main()
