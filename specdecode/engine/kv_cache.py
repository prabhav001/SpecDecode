"""Paged KV cache: a block allocator with prefix caching, plus the tensor pool.

The cache is split into fixed blocks of ``block_size`` token slots. Every
sequence owns a *block table* (list of block ids); logical position ``p`` lives
in slot ``block_table[p // bs] * bs + p % bs``.

Prefix caching: when a block is full *and its K/V has been computed for
committed tokens*, it is registered under a chain hash of
``(hash of previous block, tokens of this block)``, so a block's identity
depends on its entire prefix. A new request whose prompt starts with the same
tokens reuses those blocks (ref count + 1) and skips that part of prefill.
Blocks whose ref count drops to zero keep their hash and sit in an LRU list;
they are reused on a hit, or evicted when a fresh block is needed.

Draft and target share one ``BlockManager`` (same block ids, separate tensor
pools), so admission, preemption and speculative rollback are decided once.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass

import torch

from .config import ModelConfig
from .sequence import Sequence


@dataclass
class Block:
    block_id: int
    ref: int = 0
    hash: int | None = None
    parent_hash: int | None = None
    tokens: tuple[int, ...] | None = None  # kept to rule out hash collisions


def chain_hash(parent: int | None, tokens: tuple[int, ...]) -> int:
    return hash((parent, tokens))


class NoFreeBlocks(RuntimeError):
    pass


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16, enable_prefix_caching: bool = True):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_ids: deque[int] = deque(range(num_blocks))  # never-hashed / reset blocks
        self.evictable: OrderedDict[int, None] = OrderedDict()  # ref 0 but still hashed (LRU order)
        self.hash_to_block: dict[int, int] = {}
        # metrics
        self.prefix_query_tokens = 0
        self.prefix_hit_tokens = 0

    # ------------------------------------------------------------------ helpers
    @property
    def num_free(self) -> int:
        return len(self.free_ids) + len(self.evictable)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def _reset(self, b: Block) -> None:
        if b.hash is not None and self.hash_to_block.get(b.hash) == b.block_id:
            del self.hash_to_block[b.hash]
        b.hash = b.parent_hash = b.tokens = None

    def _take_fresh(self) -> int:
        if self.free_ids:
            bid = self.free_ids.popleft()
        elif self.evictable:
            bid, _ = self.evictable.popitem(last=False)  # evict least recently used cached block
            self._reset(self.blocks[bid])
        else:
            raise NoFreeBlocks()
        b = self.blocks[bid]
        assert b.ref == 0
        b.ref = 1
        return bid

    def _lookup(self, parent: int | None, tokens: tuple[int, ...]) -> int | None:
        h = chain_hash(parent, tokens)
        bid = self.hash_to_block.get(h)
        if bid is None:
            return None
        b = self.blocks[bid]
        if b.tokens != tokens or b.parent_hash != parent:  # hash collision
            return None
        return bid

    def _release(self, bid: int) -> None:
        b = self.blocks[bid]
        assert b.ref > 0, f"double free of block {bid}"
        b.ref -= 1
        if b.ref == 0:
            if b.hash is not None and self.hash_to_block.get(b.hash) == bid:
                self.evictable[bid] = None  # keep for future prefix hits
            else:
                self._reset(b)
                self.free_ids.append(bid)

    # ---------------------------------------------------------------- admission
    def allocate(self, seq: Sequence) -> bool:
        """Give ``seq`` blocks for all of its current tokens (prefill / recompute).

        Sets ``seq.num_cached_tokens`` to the prefix-cache hit. At least the last
        token is always recomputed, because its logits are needed. Returns False
        (and changes nothing) if there are not enough free blocks.
        """
        assert not seq.block_table, "sequence already holds blocks"
        tokens = seq.token_ids
        n = len(tokens)
        bs = self.block_size
        total = self.blocks_needed(n)

        hits: list[int] = []
        hashes: list[int] = []
        if self.enable_prefix_caching:
            parent = None
            # only blocks that end strictly before the last token can be reused
            for i in range((n - 1) // bs):
                chunk = tuple(tokens[i * bs : (i + 1) * bs])
                bid = self._lookup(parent, chunk)
                if bid is None:
                    break
                hits.append(bid)
                parent = chain_hash(parent, chunk)
                hashes.append(parent)

        hits_from_free = sum(1 for bid in hits if self.blocks[bid].ref == 0)
        if (total - len(hits)) + hits_from_free > self.num_free:
            return False

        table = []
        for bid in hits:
            b = self.blocks[bid]
            if b.ref == 0:
                self.evictable.pop(bid)
            b.ref += 1
            table.append(bid)
        for _ in range(total - len(hits)):
            table.append(self._take_fresh())

        seq.block_table = table
        seq.block_hashes = hashes
        seq.num_cached_tokens = len(hits) * bs
        self.prefix_query_tokens += n
        self.prefix_hit_tokens += seq.num_cached_tokens
        return True

    # ----------------------------------------------------------------- growth
    def can_grow(self, seq: Sequence, num_slots: int) -> bool:
        return self.blocks_needed(num_slots) - len(seq.block_table) <= self.num_free

    def grow(self, seq: Sequence, num_slots: int) -> bool:
        """Ensure the block table can hold ``num_slots`` token positions."""
        need = self.blocks_needed(num_slots) - len(seq.block_table)
        if need <= 0:
            return True
        if need > self.num_free:
            return False
        for _ in range(need):
            seq.block_table.append(self._take_fresh())
        return True

    def truncate(self, seq: Sequence, num_slots: int) -> None:
        """Speculative rollback: drop blocks that hold no position < ``num_slots``."""
        keep = self.blocks_needed(num_slots)
        assert keep >= len(seq.block_hashes), "cannot roll back into registered (committed) blocks"
        while len(seq.block_table) > keep:
            self._release(seq.block_table.pop())

    # ------------------------------------------------------------ registration
    def register(self, seq: Sequence, num_valid: int) -> None:
        """Hash full blocks whose K/V is computed for committed tokens ``[0, num_valid)``."""
        if not self.enable_prefix_caching:
            return
        bs = self.block_size
        num_valid = min(num_valid, seq.num_tokens)
        while (len(seq.block_hashes) + 1) * bs <= num_valid:
            i = len(seq.block_hashes)
            parent = seq.block_hashes[-1] if seq.block_hashes else None
            chunk = tuple(seq.token_ids[i * bs : (i + 1) * bs])
            h = chain_hash(parent, chunk)
            bid = seq.block_table[i]
            b = self.blocks[bid]
            if h not in self.hash_to_block and b.hash is None:
                b.hash, b.parent_hash, b.tokens = h, parent, chunk
                self.hash_to_block[h] = bid
            # else: an identical block is already registered (computed in parallel); keep ours private
            seq.block_hashes.append(h)

    # ------------------------------------------------------------------- free
    def free(self, seq: Sequence) -> None:
        for bid in reversed(seq.block_table):
            self._release(bid)
        seq.block_table = []
        seq.block_hashes = []
        seq.num_cached_tokens = 0

    def reset_prefix_cache(self) -> None:
        """Forget every cached block that no sequence holds (benchmarks: no cross-run hits)."""
        for bid in list(self.evictable):
            self._reset(self.blocks[bid])
            self.free_ids.append(bid)
        self.evictable.clear()

    @property
    def prefix_hit_rate(self) -> float:
        return self.prefix_hit_tokens / self.prefix_query_tokens if self.prefix_query_tokens else 0.0

    def check_invariants(self) -> None:
        refs = [0] * self.num_blocks
        assert len(set(self.free_ids)) == len(self.free_ids)
        for bid in self.free_ids:
            assert self.blocks[bid].ref == 0 and self.blocks[bid].hash is None
        for bid in self.evictable:
            assert self.blocks[bid].ref == 0 and self.blocks[bid].hash is not None
        for b in self.blocks:
            refs[b.block_id] = b.ref
            assert b.ref >= 0
        for h, bid in self.hash_to_block.items():
            assert self.blocks[bid].hash == h
        n_zero = sum(1 for r in refs if r == 0)
        assert n_zero == self.num_free, (n_zero, self.num_free)


class KVCachePool:
    """Pre-allocated K/V tensors: ``[layers, num_blocks * block_size, Hkv, D]`` each."""

    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int, dtype, device):
        slots = num_blocks * block_size
        shape = (cfg.num_hidden_layers, slots, cfg.num_key_value_heads, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.k_layers = list(self.k.unbind(0))
        self.v_layers = list(self.v.unbind(0))

    @staticmethod
    def bytes_per_block(cfg: ModelConfig, block_size: int, dtype) -> int:
        return cfg.kv_bytes_per_token(torch.empty((), dtype=dtype).element_size()) * block_size
