"""Continuous batching scheduler: waiting -> running -> finished, with preemption.

Each ``schedule()`` call returns one batch: either a prefill batch of newly
admitted requests (FCFS, admitted while KV blocks and the token budget allow)
or a decode batch of every running sequence. Prefill and decode run as
separate steps (chunked prefill is a stretch goal).

When a decode step needs a block and none is free, the *newest* running
sequence is preempted: its blocks are freed and it goes back to the front of
the waiting queue, to be recomputed later (prefix caching makes that cheaper).
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

from .kv_cache import BlockManager
from .sequence import SeqStatus, Sequence

log = logging.getLogger("specdecode.scheduler")


@dataclass
class Batch:
    kind: str  # "prefill" | "decode"
    seqs: list[Sequence]


class Scheduler:
    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int = 8192,
        lookahead: int = 0,  # extra slots a decode step writes (speculative: gamma)
    ):
        self.bm = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.lookahead = lookahead
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # ----------------------------------------------------------------------
    def schedule(self) -> Batch | None:
        batch = self._schedule_prefill()
        if batch is not None:
            return batch
        return self._schedule_decode()

    def _schedule_prefill(self) -> Batch | None:
        admitted: list[Sequence] = []
        budget = self.max_num_batched_tokens
        while self.waiting and len(self.running) + len(admitted) < self.max_num_seqs:
            seq = self.waiting[0]
            if admitted and seq.num_tokens > budget:
                break
            if not self.bm.allocate(seq):
                if not self.running and not admitted:
                    raise RuntimeError(
                        f"request {seq.seq_id} needs {self.bm.blocks_needed(seq.num_tokens)} blocks but the "
                        f"cache has {self.bm.num_blocks}; raise the KV budget or lower max_model_len"
                    )
                break
            budget -= seq.num_tokens - seq.num_cached_tokens
            self.waiting.popleft()
            seq.status = SeqStatus.RUNNING
            seq.kv_len = seq.draft_kv_len = 0
            admitted.append(seq)
        if not admitted:
            return None
        self.running.extend(admitted)
        return Batch("prefill", list(admitted))

    def _schedule_decode(self) -> Batch | None:
        if not self.running:
            return None
        scheduled: list[Sequence] = []
        queue = list(self.running)  # oldest first
        while queue:
            seq = queue.pop(0)
            need = seq.num_tokens + self.lookahead
            while not self.bm.grow(seq, need):
                if queue:
                    self._preempt(queue.pop())  # newest
                else:
                    self._preempt(seq)
                    seq = None
                    break
            if seq is not None:
                scheduled.append(seq)
        self.running = scheduled
        return Batch("decode", list(scheduled)) if scheduled else self._schedule_prefill()

    def _preempt(self, seq: Sequence) -> None:
        self.bm.free(seq)
        seq.status = SeqStatus.WAITING
        seq.kv_len = seq.draft_kv_len = 0
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)
        log.info(
            "preempted seq %d at %d tokens (total preemptions: %d)",
            seq.seq_id,
            seq.num_tokens,
            self.num_preemptions,
        )

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = SeqStatus.FINISHED
        seq.finish_reason = reason
        self.bm.free(seq)
        if seq in self.running:
            self.running.remove(seq)

    def abort(self, seq_id: int) -> Sequence | None:
        for seq in list(self.waiting):
            if seq.seq_id == seq_id:
                self.waiting.remove(seq)
                seq.status, seq.finish_reason = SeqStatus.FINISHED, "abort"
                return seq
        for seq in self.running:
            if seq.seq_id == seq_id:
                self.finish(seq, "abort")
                return seq
        return None
