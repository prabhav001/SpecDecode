"""Distillation loss: forward KL against the target's top-k distribution (+ small CE)."""

from __future__ import annotations

import torch.nn.functional as F


def topk_kl(draft_logits, t_ids, t_logp, ce_weight: float = 0.1, targets=None, temperature: float = 1.0):
    """draft_logits: [N, V]; t_ids, t_logp: [N, k] target top-k ids and log-probs (at ``temperature``).

    KL(p_target || p_draft) restricted to the target's top-k support (the rest of the
    target mass is ignored: top-20 holds almost all of it). ``targets``: the sampled
    token, for the auxiliary cross-entropy term.
    """
    d_logp = F.log_softmax(draft_logits.float() / temperature, -1).gather(-1, t_ids)  # [N, k]
    t_logp = t_logp.float()
    t_p = t_logp.exp()
    kl = (t_p * (t_logp - d_logp)).sum(-1).mean()
    if targets is not None and ce_weight > 0:
        return kl + ce_weight * F.cross_entropy(draft_logits.float(), targets)
    return kl
