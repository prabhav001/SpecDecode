"""Speculative decoding: draft proposal, verification, rejection sampling, rollback.

Rejection sampling (Leviathan et al., 2023; Chen et al., 2023). For draft token
x ~ q at a position where the target distribution is p:

    accept with probability min(1, p(x) / q(x));
    on rejection, sample from the residual  norm(max(0, p - q))  and stop;
    if all gamma drafts are accepted, sample one bonus token from p_{gamma}.

P(output = y) = q(y) min(1, p(y)/q(y)) + (1 - sum_x min(q(x), p(x))) * max(0, p(y)-q(y)) / Z
             = min(q(y), p(y)) + max(0, p(y) - q(y)) = p(y),
because Z = sum_y max(0, p(y)-q(y)) = 1 - sum_x min(p(x), q(x)). So the output
distribution is exactly the target's. With greedy (one-hot p and q) the rule
reduces to "accept while the draft equals the target argmax".
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .runner import ModelRunner, RunItem
from .sampler import logits_to_probs, params_to_tensors
from .sequence import Sequence


def verify(draft_tokens, q, p, generator=None, residual: bool = True) -> list[int]:
    """Reference single-sequence verification.

    draft_tokens: [g]; q: [g, V] draft probs; p: [g + 1, V] target probs.
    ``residual=False`` deliberately breaks the algorithm (resample from p instead
    of the residual) so the distribution test can show it catches the bug.
    """
    out: list[int] = []
    for i, x in enumerate(draft_tokens.tolist()):
        accept_prob = torch.clamp(p[i, x] / q[i, x], max=1.0)
        if torch.rand((), generator=generator, device=p.device) < accept_prob:
            out.append(x)
            continue
        dist = torch.clamp(p[i] - q[i], min=0) if residual else p[i]
        out.append(torch.multinomial(dist / dist.sum(), 1, generator=generator).item())
        return out  # stop at the first rejection
    out.append(torch.multinomial(p[-1], 1, generator=generator).item())  # bonus token
    return out


def batched_verify(
    draft: torch.Tensor, q: torch.Tensor, p: torch.Tensor, generator=None, residual: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised verification for a batch.

    draft: [B, g]; q: [B, g, V]; p: [B, g + 1, V].
    Returns (num_accepted [B], next_token [B]); sequence b keeps
    draft[b, :num_accepted[b]] followed by next_token[b].
    """
    B, g = draft.shape
    idx = draft.unsqueeze(-1)
    p_x = p[:, :g].gather(-1, idx).squeeze(-1)
    q_x = q.gather(-1, idx).squeeze(-1)
    ratio = torch.where(q_x > 0, p_x / q_x.clamp_min(1e-30), torch.zeros_like(p_x)).clamp(max=1.0)
    u = torch.rand(B, g, generator=generator, device=p.device)
    accepted = u < ratio
    n_acc = accepted.long().cumprod(-1).sum(-1)  # leading run of accepts

    rows = torch.arange(B, device=p.device)
    p_k = p[rows, n_acc]  # [B, V]
    q_pad = torch.cat([q, torch.zeros_like(q[:, :1])], dim=1)
    q_k = q_pad[rows, n_acc]  # zeros where all were accepted -> residual == p (bonus)
    dist = torch.clamp(p_k - q_k, min=0) if residual else p_k
    s = dist.sum(-1, keepdim=True)
    dist = torch.where(s > 0, dist / s.clamp_min(1e-30), p_k)  # p == q numerically: fall back to p
    nxt = torch.multinomial(dist, 1, generator=generator).squeeze(-1)
    return n_acc, nxt


def greedy_verify(draft: torch.Tensor, target_argmax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """draft: [B, g]; target_argmax: [B, g + 1]. Accept while equal; then the target's token."""
    match = draft == target_argmax[:, :-1]
    n_acc = match.long().cumprod(-1).sum(-1)
    nxt = target_argmax.gather(-1, n_acc.unsqueeze(-1)).squeeze(-1)
    return n_acc, nxt


class SpeculativeDecoder:
    """One speculative step for a batch of running sequences.

    Bookkeeping per sequence (n = num_tokens before the step):
      target cache holds [0, n-1); draft cache holds [0, draft_kv_len), draft_kv_len in {n-2, n-1}.
      1. draft feeds its pending 1-2 tokens, then gamma-1 single tokens -> d_1..d_g, q_0..q_{g-1}
      2. target feeds [t_{n-1}, d_1..d_g] in ONE pass -> p_0..p_g
      3. verify -> keep k drafts + 1 token; roll both caches back to the committed length.
    """

    def __init__(self, target: ModelRunner, draft: ModelRunner, gamma: int, residual: bool = True):
        self.target = target
        self.draft = draft
        self.gamma = gamma
        self.residual = residual
        # test hook: (draft_step_index, proposed_tokens[B]) -> tokens[B]
        self.draft_token_hook: Callable[[int, torch.Tensor], torch.Tensor] | None = None
        # stats
        self.num_steps = 0  # sequence-steps
        self.num_draft_tokens = 0
        self.num_accepted = 0
        self.num_rejections = 0  # steps that stopped before accepting all gamma
        self.accept_hist = [0] * (gamma + 1)

    def step(self, seqs: list[Sequence], generator=None):
        g = self.gamma
        params = [s.params for s in seqs]
        dev = self.target.device
        temp, top_k, top_p = params_to_tensors(params, dev)
        all_greedy = all(p.greedy for p in params)

        # ---- 1. draft proposals --------------------------------------------------
        draft_tokens, draft_probs = [], []
        items = [RunItem(s.token_ids[s.draft_kv_len :], s.draft_kv_len, s.block_table) for s in seqs]
        for j in range(g):
            logits = self.draft.run(items)  # [B, V]
            if all_greedy:
                tok = logits.argmax(-1)
            else:
                q = logits_to_probs(logits, temp, top_k, top_p)
                draft_probs.append(q)
                tok = torch.multinomial(q, 1, generator=generator).squeeze(-1)
            if self.draft_token_hook is not None:
                tok = self.draft_token_hook(j, tok)
            draft_tokens.append(tok)
            for s, it in zip(seqs, items):
                s.draft_kv_len = it.start + len(it.tokens)
            if j < g - 1:
                tl = tok.tolist()
                items = [RunItem([tl[b]], s.draft_kv_len, s.block_table) for b, s in enumerate(seqs)]
        draft = torch.stack(draft_tokens, dim=1)  # [B, g]

        # ---- 2. target scores all drafts in one pass ------------------------------
        dl = draft.tolist()
        t_items = [
            RunItem([s.token_ids[-1]] + dl[b], s.kv_len, s.block_table, logits="all")
            for b, s in enumerate(seqs)
        ]
        t_logits = self.target.run(t_items).view(len(seqs), g + 1, -1)

        # ---- 3. verify ----------------------------------------------------------
        if all_greedy:
            n_acc, nxt = greedy_verify(draft, t_logits.argmax(-1))
        else:
            q = torch.stack(draft_probs, dim=1)
            p = logits_to_probs(t_logits, temp, top_k, top_p)
            n_acc, nxt = batched_verify(draft, q, p, generator, residual=self.residual)

        new_tokens: list[list[int]] = []
        for b in range(len(seqs)):
            k = int(n_acc[b])
            new_tokens.append(dl[b][:k] + [int(nxt[b])])
            self.accept_hist[k] += 1
            self.num_accepted += k
            self.num_rejections += int(k < g)
        self.num_steps += len(seqs)
        self.num_draft_tokens += g * len(seqs)
        return new_tokens

    # ---- acceptance statistics -------------------------------------------------
    @property
    def alpha(self) -> float:
        """Per-token acceptance rate: MLE under the i.i.d. model (accepts / evaluated positions)."""
        evaluated = self.num_accepted + self.num_rejections
        return self.num_accepted / evaluated if evaluated else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        return (self.num_accepted + self.num_steps) / self.num_steps if self.num_steps else 0.0

    def stats(self) -> dict:
        return {
            "gamma": self.gamma,
            "steps": self.num_steps,
            "draft_tokens": self.num_draft_tokens,
            "accepted": self.num_accepted,
            "acceptance_rate": self.num_accepted / self.num_draft_tokens if self.num_draft_tokens else 0.0,
            "alpha": self.alpha,
            "measured_tokens_per_step": self.mean_tokens_per_step,
            "predicted_tokens_per_step": expected_tokens_per_step(self.alpha, self.gamma),
            "accept_hist": list(self.accept_hist),
        }


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """E[tokens per target pass] = (1 - alpha^(gamma+1)) / (1 - alpha)."""
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)
