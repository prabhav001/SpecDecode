"""Paged KV allocator: allocation, growth, freeing, prefix hits, eviction, rollback."""

import pytest

from specdecode.engine.kv_cache import BlockManager
from specdecode.engine.sequence import SamplingParams, Sequence


def seq(tokens):
    return Sequence(list(tokens), SamplingParams())


def test_allocate_and_free_returns_all_blocks():
    bm = BlockManager(10, block_size=4)
    s = seq(range(10))  # 3 blocks
    assert bm.allocate(s)
    assert len(s.block_table) == 3 and bm.num_free == 7
    bm.free(s)
    assert bm.num_free == 10 and s.block_table == []
    bm.check_invariants()


def test_allocate_fails_cleanly_when_full():
    bm = BlockManager(2, block_size=4)
    s = seq(range(9))  # needs 3
    assert not bm.allocate(s)
    assert bm.num_free == 2 and s.block_table == []
    bm.check_invariants()


def test_grow_appends_blocks_only_when_needed():
    bm = BlockManager(4, block_size=4)
    s = seq(range(4))
    bm.allocate(s)
    assert len(s.block_table) == 1
    assert bm.grow(s, 4) and len(s.block_table) == 1
    assert bm.grow(s, 5) and len(s.block_table) == 2
    assert bm.grow(s, 16) and len(s.block_table) == 4
    assert not bm.grow(s, 17)
    bm.check_invariants()


def test_truncate_frees_tail_blocks():
    bm = BlockManager(8, block_size=4)
    s = seq(range(5))
    bm.allocate(s)
    bm.grow(s, 5 + 8)  # 4 blocks (speculative lookahead)
    assert len(s.block_table) == 4
    bm.truncate(s, 6)
    assert len(s.block_table) == 2 and bm.num_free == 6
    bm.check_invariants()


def _commit(bm, s):
    """Pretend the whole sequence was computed and committed."""
    bm.register(s, s.num_tokens)


def test_prefix_hit_shares_blocks_and_skips_prefill():
    bm = BlockManager(20, block_size=4)
    sys_prompt = list(range(100, 112))  # 3 full blocks
    a = seq(sys_prompt + [1, 2])
    bm.allocate(a)
    _commit(bm, a)
    b = seq(sys_prompt + [7, 8, 9])
    assert bm.allocate(b)
    assert b.num_cached_tokens == 12
    assert b.block_table[:3] == a.block_table[:3]
    assert b.block_table[3] != a.block_table[3]
    assert all(bm.blocks[i].ref == 2 for i in a.block_table[:3])
    bm.check_invariants()


def test_chain_hash_depends_on_prefix():
    bm = BlockManager(20, block_size=4)
    a = seq([1, 2, 3, 4, 5, 6, 7, 8, 0])
    bm.allocate(a)
    _commit(bm, a)
    b = seq([9, 9, 9, 9, 5, 6, 7, 8, 0])  # same 2nd block, different first block
    bm.allocate(b)
    assert b.num_cached_tokens == 0


def test_full_prompt_hit_still_recomputes_last_token():
    bm = BlockManager(20, block_size=4)
    a = seq(range(8))
    bm.allocate(a)
    _commit(bm, a)
    b = seq(range(8))  # identical, block-aligned
    bm.allocate(b)
    assert b.num_cached_tokens == 4  # the last block is recomputed so logits exist
    assert b.num_cached_tokens < b.num_tokens


def test_freed_hashed_blocks_are_reused_then_evicted():
    bm = BlockManager(4, block_size=4)
    a = seq(range(9))  # 3 blocks, 2 full
    bm.allocate(a)
    _commit(bm, a)
    bm.free(a)
    assert bm.num_free == 4 and len(bm.evictable) == 2
    b = seq(list(range(8)) + [42])
    assert bm.allocate(b) and b.num_cached_tokens == 8  # reused from the evictable list
    bm.free(b)
    c = seq(range(1000, 1016))  # 4 fresh blocks: must evict every cached one
    assert bm.allocate(c)
    assert bm.hash_to_block == {}  # every cached block was evicted
    bm.check_invariants()
    d = seq(list(range(8)) + [42])
    bm.free(c)
    bm.allocate(d)
    assert d.num_cached_tokens == 0  # evicted


def test_register_is_incremental_during_decode():
    bm = BlockManager(10, block_size=4)
    s = seq(range(3))
    bm.allocate(s)
    for t in range(3, 10):
        bm.grow(s, s.num_tokens + 1)
        s.token_ids.append(t)
        bm.register(s, s.num_tokens - 1)
    assert len(s.block_hashes) == 2  # 9 committed-with-KV tokens -> 2 full blocks
    other = seq(list(range(8)) + [99])
    bm.allocate(other)
    assert other.num_cached_tokens == 8


def test_cannot_truncate_into_registered_blocks():
    bm = BlockManager(10, block_size=4)
    s = seq(range(9))
    bm.allocate(s)
    _commit(bm, s)
    with pytest.raises(AssertionError):
        bm.truncate(s, 3)


def test_hash_collision_is_not_a_hit():
    bm = BlockManager(10, block_size=4)
    a = seq(range(9))
    bm.allocate(a)
    _commit(bm, a)
    # corrupt the stored tokens to simulate a collision on the same hash
    bm.blocks[a.block_table[0]].tokens = (9, 9, 9, 9)
    b = seq(range(9))
    bm.allocate(b)
    assert b.num_cached_tokens == 0


def test_disabled_prefix_caching():
    bm = BlockManager(10, block_size=4, enable_prefix_caching=False)
    a = seq(range(9))
    bm.allocate(a)
    _commit(bm, a)
    b = seq(range(9))
    bm.allocate(b)
    assert b.num_cached_tokens == 0
