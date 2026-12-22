"""Engine entry point.

    llm = LLM("models/Qwen3-1.7B", draft="models/Qwen3-0.6B", num_speculative_tokens=4)
    outs = llm.generate(["Hello"], SamplingParams(temperature=0, max_tokens=64))

``add_request`` / ``step`` are the streaming interface the server drives.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import torch

from .kv_cache import BlockManager, KVCachePool
from .loader import load_model
from .model import TransformerLM
from .runner import ModelRunner, RunItem
from .sampler import logits_to_probs, params_to_tensors, sample, topk_logprobs
from .scheduler import Scheduler
from .sequence import SamplingParams, SeqStatus, Sequence
from .speculative import SpeculativeDecoder


@dataclass
class StepOutput:
    seq_id: int
    new_token_ids: list[int]
    finished: bool
    finish_reason: str | None


@dataclass
class RequestOutput:
    seq_id: int
    prompt_token_ids: list[int]
    token_ids: list[int]
    text: str | None
    finish_reason: str | None
    metrics: dict = field(default_factory=dict)


def _resolve_dtype(dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype]


class LLM:
    def __init__(
        self,
        model: str | TransformerLM,
        draft: str | TransformerLM | None = None,
        *,
        dtype="bf16",
        device: str | None = None,
        block_size: int = 16,
        num_blocks: int | None = None,
        gpu_memory_utilization: float = 0.85,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int = 8192,
        max_model_len: int | None = None,
        num_speculative_tokens: int = 4,
        enable_prefix_caching: bool = True,
        seed: int = 0,
        tokenizer=None,
        spec_residual: bool = True,  # False = deliberately broken rejection sampling (tests only)
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = _resolve_dtype(dtype)
        self.model_path = model if isinstance(model, str) else None
        self.model = load_model(model, self.dtype, self.device) if isinstance(model, str) else model
        self.draft_path = draft if isinstance(draft, str) else None
        self.draft = load_model(draft, self.dtype, self.device) if isinstance(draft, str) else draft
        self.cfg = self.model.cfg
        if self.draft is not None and self.draft.cfg.vocab_size != self.cfg.vocab_size:
            raise ValueError("draft and target must share a vocabulary")
        self.max_model_len = min(
            max_model_len or self.cfg.max_position_embeddings, self.cfg.max_position_embeddings
        )
        self.block_size = block_size
        self.gamma = num_speculative_tokens if self.draft is not None else 0

        bytes_per_block = KVCachePool.bytes_per_block(self.cfg, block_size, self.dtype)
        if self.draft is not None:
            bytes_per_block += KVCachePool.bytes_per_block(self.draft.cfg, block_size, self.dtype)
        if num_blocks is None:
            if self.device.type == "cuda":
                free, total = torch.cuda.mem_get_info(self.device)
                budget = free - (1 - gpu_memory_utilization) * total
                budget -= 1 << 30  # headroom for activations / logits
                num_blocks = int(budget // bytes_per_block)
            else:
                num_blocks = int((512 << 20) // bytes_per_block)
            if num_blocks <= 0:
                raise RuntimeError("not enough memory for the KV cache")
        self.num_blocks = num_blocks
        self.kv_cache_bytes = num_blocks * bytes_per_block

        self.block_manager = BlockManager(num_blocks, block_size, enable_prefix_caching)
        self.pool = KVCachePool(self.cfg, num_blocks, block_size, self.dtype, self.device)
        self.runner = ModelRunner(self.model, self.pool, block_size, self.device)
        self.draft_runner = None
        self.spec: SpeculativeDecoder | None = None
        if self.draft is not None:
            self.draft_pool = KVCachePool(self.draft.cfg, num_blocks, block_size, self.dtype, self.device)
            self.draft_runner = ModelRunner(self.draft, self.draft_pool, block_size, self.device)
            self.spec = SpeculativeDecoder(self.runner, self.draft_runner, self.gamma, residual=spec_residual)

        self.scheduler = Scheduler(
            self.block_manager, max_num_seqs, max_num_batched_tokens, lookahead=self.gamma
        )
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        self.seqs: dict[int, Sequence] = {}
        self.eos_ids = set(self.cfg.eos_token_ids)
        self._tokenizer = tokenizer
        self.num_steps = {"prefill": 0, "decode": 0}
        self._sleep = float(os.environ.get("SPECDECODE_INJECT_SLEEP_MS", "0")) / 1000.0  # perf-CI demo

    # ------------------------------------------------------------------ tokenizer
    @property
    def tokenizer(self):
        if self._tokenizer is None and self.model_path is not None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        return self._tokenizer

    # ------------------------------------------------------------------ requests
    def add_request(
        self, prompt: str | list[int], params: SamplingParams | None = None, arrival_time: float | None = None
    ) -> int:
        params = params or SamplingParams()
        if params.logprobs and self.spec is not None:
            raise ValueError("logprobs are recorded by the plain (non-speculative) engine only")
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if len(ids) >= self.max_model_len:
            raise ValueError(f"prompt of {len(ids)} tokens exceeds max_model_len={self.max_model_len}")
        seq = Sequence(ids, params, arrival_time)
        self.seqs[seq.seq_id] = seq
        self.scheduler.add(seq)
        return seq.seq_id

    def abort(self, seq_id: int) -> None:
        self.scheduler.abort(seq_id)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    # ---------------------------------------------------------------------- step
    def step(self) -> list[StepOutput]:
        batch = self.scheduler.schedule()
        if batch is None:
            return []
        if self._sleep:
            time.sleep(self._sleep)
        self.num_steps[batch.kind] += 1
        if batch.kind == "prefill":
            new = self._prefill(batch.seqs)
        elif self.spec is not None:
            new = self.spec.step(batch.seqs, self.generator)
        else:
            new = self._decode(batch.seqs)
        return self._postprocess(batch.seqs, new)

    def _sample(self, logits: torch.Tensor, seqs: list[Sequence]) -> list[list[int]]:
        params = [s.params for s in seqs]
        if all(p.greedy for p in params):
            toks = logits.argmax(-1)
        else:
            t, k, p = params_to_tensors(params, logits.device)
            toks = sample(logits_to_probs(logits, t, k, p), self.generator)
        self._record_logprobs(logits, seqs)
        return [[int(x)] for x in toks.tolist()]

    def _record_logprobs(self, logits: torch.Tensor, seqs: list[Sequence]) -> None:
        want = [(i, s) for i, s in enumerate(seqs) if s.params.logprobs > 0]
        if not want:
            return
        k = max(s.params.logprobs for _, s in want)
        rows = torch.tensor([i for i, _ in want], device=logits.device)
        temps = torch.tensor([max(s.params.temperature, 0.0) for _, s in want], device=logits.device)
        ids, vals = topk_logprobs(logits[rows], temps, k)
        for (_, s), i_row, v_row in zip(want, ids.tolist(), vals.tolist()):
            s.topk_ids.append(i_row[: s.params.logprobs])
            s.topk_logprobs.append(v_row[: s.params.logprobs])

    def _prefill(self, seqs: list[Sequence]) -> list[list[int]]:
        items = [
            RunItem(s.token_ids[s.num_cached_tokens :], s.num_cached_tokens, s.block_table) for s in seqs
        ]
        logits = self.runner.run(items)
        if self.draft_runner is not None:
            self.draft_runner.run(
                [RunItem(it.tokens, it.start, it.block_table, logits="none") for it in items]
            )
        for s in seqs:
            s.kv_len = s.draft_kv_len = s.num_tokens
        return self._sample(logits, seqs)

    def _decode(self, seqs: list[Sequence]) -> list[list[int]]:
        items = [RunItem([s.token_ids[-1]], s.kv_len, s.block_table) for s in seqs]
        logits = self.runner.run(items)
        for s in seqs:
            s.kv_len = s.num_tokens
        return self._sample(logits, seqs)

    def _postprocess(self, seqs: list[Sequence], new_tokens: list[list[int]]) -> list[StepOutput]:
        now = time.perf_counter()
        outs = []
        for s, toks in zip(seqs, new_tokens):
            accepted: list[int] = []
            reason = None
            for t in toks:
                accepted.append(t)
                n_out = s.num_output_tokens + len(accepted)
                if not s.params.ignore_eos and (t in self.eos_ids or t in s.params.stop_token_ids):
                    reason = "stop"
                elif n_out >= s.params.max_tokens or s.prompt_len + n_out >= self.max_model_len:
                    reason = "length"
                if reason:
                    break
            s.token_ids.extend(accepted)
            if s.first_token_time is None:
                s.first_token_time = now
            s.token_times.extend([now] * len(accepted))
            if reason:
                self.scheduler.finish(s, reason)
            else:
                # committed: target holds [0, n-1); draft at most that; roll back the rest
                s.kv_len = s.num_tokens - 1
                s.draft_kv_len = min(s.draft_kv_len, s.kv_len) if self.draft is not None else s.kv_len
                self.block_manager.truncate(s, max(s.kv_len, s.draft_kv_len))
                self.block_manager.register(s, min(s.kv_len, s.draft_kv_len))
            outs.append(StepOutput(s.seq_id, accepted, reason is not None, reason))
        return outs

    # ----------------------------------------------------------------- offline
    def generate(
        self, prompts, params: SamplingParams | list[SamplingParams] | None = None, decode: bool = True
    ) -> list[RequestOutput]:
        if isinstance(prompts, (str,)) or (prompts and isinstance(prompts[0], int)):
            prompts = [prompts]
        params_list = params if isinstance(params, list) else [params or SamplingParams()] * len(prompts)
        ids = [self.add_request(p, sp) for p, sp in zip(prompts, params_list)]
        while self.has_unfinished():
            self.step()
        return [self._output(self.seqs.pop(i), decode) for i in ids]

    def _output(self, s: Sequence, decode: bool) -> RequestOutput:
        text = None
        if decode and self.tokenizer is not None:
            text = self.tokenizer.decode(s.output_token_ids, skip_special_tokens=True)
        return RequestOutput(
            s.seq_id,
            s.token_ids[: s.prompt_len],
            s.output_token_ids,
            text,
            s.finish_reason,
            request_metrics(s),
        )

    def pop_finished(self, seq_id: int) -> Sequence | None:
        s = self.seqs.get(seq_id)
        if s is not None and s.status == SeqStatus.FINISHED:
            return self.seqs.pop(seq_id)
        return None

    def stats(self) -> dict:
        d = {
            "num_blocks": self.num_blocks,
            "blocks_used": self.block_manager.num_used,
            "kv_cache_bytes": self.kv_cache_bytes,
            "prefix_cache_hit_rate": self.block_manager.prefix_hit_rate,
            "preemptions": self.scheduler.num_preemptions,
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "steps": dict(self.num_steps),
        }
        if self.spec is not None:
            d["speculative"] = self.spec.stats()
        return d


def emissions(token_times: list[float]) -> list[tuple[float, int]]:
    """Group per-token timestamps into emissions: (time, tokens delivered at that time).

    A plain decode step emits one token; a speculative step emits up to gamma + 1 at once.
    """
    out: list[tuple[float, int]] = []
    for t in token_times:
        if out and out[-1][0] == t:
            out[-1] = (t, out[-1][1] + 1)
        else:
            out.append((t, 1))
    return out


def per_token_itl(token_times: list[float]) -> list[float]:
    """Inter-token latency per token: each emission's gap is spread evenly over the tokens it
    delivered. (Raw gaps between emissions overstate speculative ITL by up to gamma + 1 times,
    because one gap delivers several tokens.)"""
    em = emissions(token_times)
    itl: list[float] = []
    for (t0, _), (t1, k) in zip(em, em[1:]):
        itl.extend([(t1 - t0) / k] * k)
    return itl


def request_metrics(s: Sequence) -> dict:
    t = s.token_times
    em = emissions(t)
    return {
        "prompt_tokens": s.prompt_len,
        "output_tokens": s.num_output_tokens,
        "ttft": (s.first_token_time - s.arrival_time) if s.first_token_time else None,
        "e2e": (t[-1] - s.arrival_time) if t else None,
        # time per output token after the first (vLLM's TPOT definition)
        "tpot": ((t[-1] - t[0]) / (len(t) - 1)) if len(t) > 1 else None,
        "itl": per_token_itl(t),
        "emission_gaps": [b[0] - a[0] for a, b in zip(em, em[1:])],  # stalls; NOT a per-token latency
        "tokens_per_emission": (len(t) / len(em)) if em else None,
        "preemptions": s.num_preemptions,
    }
