"""Attention backends.

The transformer layers call ``ctx.attend(layer_idx, q, k, v)`` with RoPE
already applied, so the model is unaware of how K/V are stored:

* ``DenseCausal``     – no cache, whole sequences, ``[B, T, H, D]``. Used for
                        the reference loop, perplexity and draft training.
* ``ContiguousKV``    – the Step 1 contiguous cache: per-layer ``[B, Hkv, T, D]``
                        tensors that grow by concatenation.
* ``PagedAttention``  – the paged cache: tokens are packed ``[N, H, D]``; K/V
                        are written into a slot pool through ``slot_mapping`` and
                        read back through block tables. The read is a PyTorch
                        gather into a padded contiguous tensor followed by SDPA:
                        slow but obviously correct (a Triton kernel can replace it).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# torch >= 2.5: SDPA shares KV heads across query-head groups without materialising copies
def _probe_gqa() -> bool:
    try:
        q, kv = torch.zeros(1, 2, 1, 4), torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(q, kv, kv, enable_gqa=True)
        return True
    except TypeError:
        return False


_HAS_GQA = _probe_gqa()


def _expand_kv(x: torch.Tensor, n_rep: int, head_dim_axis: int) -> torch.Tensor:
    # Same convention as HF repeat_kv: kv head j serves query heads [j*n_rep, (j+1)*n_rep).
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=head_dim_axis)


class DenseCausal:
    """No cache. q: [B, T, H, D], k/v: [B, T, Hkv, D]."""

    def attend(self, layer_idx: int, q, k, v):
        n_rep = q.shape[-2] // k.shape[-2]
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, T, D]
        k, v = _expand_kv(k, n_rep, 1), _expand_kv(v, n_rep, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return o.transpose(1, 2)


class ContiguousKV:
    """Contiguous per-layer cache for equal-length batches (the Step 1 reference)."""

    def __init__(self, num_layers: int):
        self.k: list[torch.Tensor | None] = [None] * num_layers
        self.v: list[torch.Tensor | None] = [None] * num_layers

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[2]

    def attend(self, layer_idx: int, q, k, v):
        n_rep = q.shape[-2] // k.shape[-2]
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H*, T, D]
        if self.k[layer_idx] is not None:
            k = torch.cat([self.k[layer_idx], k], dim=2)
            v = torch.cat([self.v[layer_idx], v], dim=2)
        self.k[layer_idx], self.v[layer_idx] = k, v
        k, v = _expand_kv(k, n_rep, 1), _expand_kv(v, n_rep, 1)
        t_q, t_k = q.shape[2], k.shape[2]
        if t_q == 1:
            o = F.scaled_dot_product_attention(q, k, v)
        elif t_q == t_k:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # chunk appended after a cached prefix: causal with an offset
            qpos = torch.arange(t_k - t_q, t_k, device=q.device)[:, None]
            mask = torch.arange(t_k, device=q.device)[None, :] <= qpos
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return o.transpose(1, 2)


@dataclass
class PagedAttention:
    """Attention metadata for one engine step over a paged KV pool.

    Shapes (N packed query tokens, B sequences, Lmax longest query run,
    Cmax longest context):
      k_cache/v_cache[layer]: [num_slots, Hkv, D]
      slot_mapping:  [N]        slot each new token's K/V is written to
      q_index:       [B, Lmax]  index into the packed tokens (padding -> 0)
      q_valid:       [B, Lmax]  bool
      kv_slots:      [B, Cmax]  slot of every context position (padding -> 0)
      attn_mask:     [B, 1, Lmax, Cmax] bool, True = may attend
    """

    k_cache: list[torch.Tensor]
    v_cache: list[torch.Tensor]
    slot_mapping: torch.Tensor
    q_index: torch.Tensor
    q_valid: torch.Tensor
    kv_slots: torch.Tensor
    attn_mask: torch.Tensor

    def attend(self, layer_idx: int, q, k, v):
        kc, vc = self.k_cache[layer_idx], self.v_cache[layer_idx]
        # 1) write the new tokens' K/V into their slots (all sequences, before any read)
        kc[self.slot_mapping] = k
        vc[self.slot_mapping] = v
        # 2) gather each sequence's context through its block table
        n_rep = q.shape[-2] // k.shape[-2]
        qb = q[self.q_index].transpose(1, 2)  # [B, H, Lmax, D]
        kb = kc[self.kv_slots].transpose(1, 2)  # [B, Hkv, Cmax, D]
        vb = vc[self.kv_slots].transpose(1, 2)
        if _HAS_GQA and n_rep > 1:
            o = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=self.attn_mask, enable_gqa=True)
        else:
            kb, vb = _expand_kv(kb, n_rep, 1), _expand_kv(vb, n_rep, 1)
            o = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=self.attn_mask)
        # 3) unpad back to packed order
        return o.transpose(1, 2)[self.q_valid]  # [N, H, D]
