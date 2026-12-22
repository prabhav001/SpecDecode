"""Turns a list of per-sequence work items into one packed forward pass."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .attention import PagedAttention
from .kv_cache import KVCachePool
from .model import TransformerLM


@dataclass
class RunItem:
    tokens: list[int]  # new tokens to feed
    start: int  # position of tokens[0]; K/V for [0, start) is already cached
    block_table: list[int]
    logits: str = "last"  # "last" | "all" | "none"


class ModelRunner:
    def __init__(self, model: TransformerLM, pool: KVCachePool, block_size: int, device):
        self.model = model
        self.pool = pool
        self.block_size = block_size
        self.device = torch.device(device)

    def build(self, items: list[RunItem]):
        bs = self.block_size
        input_ids, positions, slots, logit_idx = [], [], [], []
        lens = [len(it.tokens) for it in items]
        ctx_lens = [it.start + n for it, n in zip(items, lens)]
        offset = 0
        for it, n in zip(items, lens):
            bt = it.block_table
            for j, tok in enumerate(it.tokens):
                p = it.start + j
                input_ids.append(tok)
                positions.append(p)
                slots.append(bt[p // bs] * bs + p % bs)
            if it.logits == "last":
                logit_idx.append(offset + n - 1)
            elif it.logits == "all":
                logit_idx.extend(range(offset, offset + n))
            offset += n

        dev = self.device
        B, Lmax, Cmax = len(items), max(lens), max(ctx_lens)
        lens_t = torch.tensor(lens)
        starts_t = torch.tensor([it.start for it in items])
        ctx_t = torch.tensor(ctx_lens)
        offsets = torch.cumsum(lens_t, 0) - lens_t
        ar_l = torch.arange(Lmax)
        q_valid = ar_l[None, :] < lens_t[:, None]
        q_index = torch.where(q_valid, offsets[:, None] + ar_l[None, :], torch.zeros(()).long())
        qpos = starts_t[:, None] + ar_l[None, :]  # [B, Lmax]

        maxb = max(len(it.block_table) for it in items)
        bt = torch.zeros(B, maxb, dtype=torch.long)
        for i, it in enumerate(items):
            bt[i, : len(it.block_table)] = torch.tensor(it.block_table, dtype=torch.long)
        ar_c = torch.arange(Cmax)
        kv_valid = ar_c[None, :] < ctx_t[:, None]
        kv_slots = bt[:, ar_c // bs] * bs + ar_c % bs
        kv_slots = torch.where(kv_valid, kv_slots, torch.zeros(()).long())

        mask = (ar_c[None, None, :] <= qpos[:, :, None]) & kv_valid[:, None, :]
        mask[:, :, 0] |= ~q_valid  # padded query rows attend to something (output discarded)

        ctx = PagedAttention(
            k_cache=self.pool.k_layers,
            v_cache=self.pool.v_layers,
            slot_mapping=torch.tensor(slots, dtype=torch.long).to(dev),
            q_index=q_index.to(dev),
            q_valid=q_valid.to(dev),
            kv_slots=kv_slots.to(dev),
            attn_mask=mask.unsqueeze(1).to(dev),
        )
        ids = torch.tensor(input_ids, dtype=torch.long).to(dev)
        pos = torch.tensor(positions, dtype=torch.long).to(dev)
        return ids, pos, ctx, torch.tensor(logit_idx, dtype=torch.long).to(dev)

    @torch.inference_mode()
    def run(self, items: list[RunItem]) -> torch.Tensor | None:
        """Returns logits (fp32) for the requested positions, in item order, or None."""
        ids, pos, ctx, logit_idx = self.build(items)
        h = self.model.forward_hidden(ids, pos, ctx)
        if logit_idx.numel() == 0:
            return None
        return self.model.compute_logits(h[logit_idx]).float()
