"""Loads distillation shards and builds padded training batches."""

from __future__ import annotations

import glob
import os
import random

import torch


def load_shards(path: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(path, "shard_*.pt")))
    if not files:
        raise FileNotFoundError(f"no shards in {path}")
    out = []
    for f in files:
        out.extend(torch.load(f, weights_only=True))
    return out


def batches(examples: list[dict], max_tokens: int, seed: int = 0, shuffle: bool = True, max_len: int = 2048):
    """Yield padded batches holding at most ~max_tokens tokens (length-bucketed)."""
    idx = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    # bucket by length within windows of 100 to cut padding but keep randomness
    chunks = [
        sorted(idx[i : i + 100], key=lambda j: len(examples[j]["tokens"])) for i in range(0, len(idx), 100)
    ]
    order = [j for c in chunks for j in c]
    batch, longest = [], 0
    groups = []
    for j in order:
        n = min(len(examples[j]["tokens"]), max_len)
        if batch and max(longest, n) * (len(batch) + 1) > max_tokens:
            groups.append(batch)
            batch, longest = [], 0
        batch.append(j)
        longest = max(longest, n)
    if batch:
        groups.append(batch)
    if shuffle:
        random.Random(seed + 1).shuffle(groups)
    for g in groups:
        yield collate([examples[j] for j in g], max_len)


def collate(exs: list[dict], max_len: int = 2048) -> dict:
    """Returns input ids [B, T] and, for the M supervised positions, (row, col) indices,
    target top-k ids/log-probs [M, k] and the sampled next token [M]."""
    T = min(max(len(e["tokens"]) for e in exs), max_len)
    B = len(exs)
    ids = torch.zeros(B, T, dtype=torch.long)
    rows, cols, t_ids, t_lp, nxt = [], [], [], [], []
    for b, e in enumerate(exs):
        tok = e["tokens"][:T].long()
        ids[b, : len(tok)] = tok
        pl = e["prompt_len"]
        n = min(e["topk_ids"].shape[0], T - pl)  # response positions that fit
        if n <= 0:
            continue
        # logits at position pl - 1 + j predict response token j
        pos = torch.arange(pl - 1, pl - 1 + n)
        rows.append(torch.full((n,), b))
        cols.append(pos)
        t_ids.append(e["topk_ids"][:n].long())
        t_lp.append(e["topk_logprobs"][:n].float())
        nxt.append(tok[pl : pl + n])
    return {
        "input_ids": ids,
        "rows": torch.cat(rows),
        "cols": torch.cat(cols),
        "topk_ids": torch.cat(t_ids),
        "topk_logprobs": torch.cat(t_lp),
        "targets": torch.cat(nxt),
    }
