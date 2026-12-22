"""Request state tracked by the scheduler and block manager."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from enum import Enum


@dataclass
class SamplingParams:
    temperature: float = 1.0  # 0 => greedy
    top_p: float = 1.0
    top_k: int = -1  # -1 => disabled
    max_tokens: int = 64
    ignore_eos: bool = False
    stop_token_ids: tuple[int, ...] = ()
    logprobs: int = 0  # >0: record the top-k log-probs of every generated position (distillation)

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0


class SeqStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


_ids = itertools.count()


class Sequence:
    """One request. ``token_ids`` = prompt + everything generated so far.

    KV bookkeeping invariant between steps: the target cache holds K/V for
    positions ``[0, kv_len)`` and ``kv_len == num_tokens - 1`` (the newest
    token is fed on the next step). The draft cache holds ``[0, draft_kv_len)``
    with ``draft_kv_len <= kv_len``.
    """

    def __init__(
        self, prompt_token_ids: list[int], params: SamplingParams, arrival_time: float | None = None
    ):
        if not prompt_token_ids:
            raise ValueError("empty prompt")
        self.seq_id = next(_ids)
        self.params = params
        self.token_ids: list[int] = list(prompt_token_ids)
        self.prompt_len = len(prompt_token_ids)
        self.status = SeqStatus.WAITING
        self.finish_reason: str | None = None

        # paged KV state
        self.block_table: list[int] = []
        self.block_hashes: list[int] = []  # chain hashes of the leading full, registered blocks
        self.num_cached_tokens = 0  # prefix-cache hit for the current admission
        self.kv_len = 0
        self.draft_kv_len = 0

        # metrics
        self.arrival_time = time.perf_counter() if arrival_time is None else arrival_time
        self.first_token_time: float | None = None
        self.token_times: list[float] = []
        self.num_preemptions = 0

        # distillation soft labels (only when params.logprobs > 0)
        self.topk_ids: list[list[int]] = []
        self.topk_logprobs: list[list[float]] = []

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def output_token_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len :]

    @property
    def num_output_tokens(self) -> int:
        return len(self.token_ids) - self.prompt_len

    @property
    def is_finished(self) -> bool:
        return self.status == SeqStatus.FINISHED

    def __repr__(self) -> str:
        return f"Sequence(id={self.seq_id}, tokens={self.num_tokens}, status={self.status.value})"
