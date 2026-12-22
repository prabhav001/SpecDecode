"""Steps 1.2-1.4: continuous batching, paged KV, prefix caching, preemption — all token-exact."""

import random

import pytest
import torch

from specdecode.engine import LLM, SamplingParams

GREEDY = dict(temperature=0.0, ignore_eos=True)


def make_llm(model, **kw):
    kw.setdefault("num_blocks", 512)
    kw.setdefault("block_size", 16)
    return LLM(model, dtype="fp32", device="cpu", **kw)


@pytest.mark.parametrize("block_size", [1, 4, 16])
def test_batched_paged_token_exact(our_model, prompts, hf_greedy, block_size):
    llm = make_llm(our_model, block_size=block_size, num_blocks=8192 // block_size)
    outs = llm.generate(prompts, SamplingParams(max_tokens=len(hf_greedy[0]), **GREEDY))
    for i, (o, ref) in enumerate(zip(outs, hf_greedy)):
        assert o.token_ids == ref, f"prompt {i}"
    assert llm.block_manager.num_free == llm.num_blocks  # nothing leaked
    llm.block_manager.check_invariants()


def test_random_arrival_token_exact(our_model, prompts, hf_greedy):
    """Requests join and leave the running batch at random steps."""
    llm = make_llm(our_model, max_num_seqs=8)
    rng = random.Random(0)
    pending = list(range(len(prompts)))
    rng.shuffle(pending)
    id_to_idx, done = {}, {}
    while pending or llm.has_unfinished():
        for _ in range(rng.randint(0, 3)):
            if pending:
                i = pending.pop()
                sid = llm.add_request(prompts[i], SamplingParams(max_tokens=len(hf_greedy[i]), **GREEDY))
                id_to_idx[sid] = i
        for out in llm.step():
            if out.finished:
                done[id_to_idx[out.seq_id]] = llm.pop_finished(out.seq_id).output_token_ids
    assert len(done) == len(prompts)
    for i, ref in enumerate(hf_greedy):
        assert done[i] == ref, f"prompt {i}"


def test_varied_max_tokens_and_retirement(our_model, prompts, hf_greedy):
    llm = make_llm(our_model)
    lens = [1 + (7 * i) % len(hf_greedy[0]) for i in range(len(prompts))]
    outs = llm.generate(prompts, [SamplingParams(max_tokens=n, **GREEDY) for n in lens])
    for o, ref, n in zip(outs, hf_greedy, lens):
        assert o.token_ids == ref[:n] and o.finish_reason == "length"


def test_eos_stops_sequence(our_model, prompts, hf_greedy):
    llm = make_llm(our_model)
    ref = hf_greedy[0]
    eos = ref[5]
    first = ref.index(eos)
    out = llm.generate([prompts[0]], SamplingParams(temperature=0, max_tokens=64, stop_token_ids=(eos,)))[0]
    assert out.token_ids == ref[: first + 1] and out.finish_reason == "stop"


def test_prefix_caching_hits_and_stays_exact(our_model):
    rng = random.Random(5)
    shared = [rng.randrange(320) for _ in range(200)]
    ps = [shared + [rng.randrange(320) for _ in range(rng.randint(1, 20))] for _ in range(6)]
    params = SamplingParams(max_tokens=16, **GREEDY)
    ref = make_llm(our_model, enable_prefix_caching=False).generate(ps, params)

    llm = make_llm(our_model)
    first = llm.generate(ps[:1], params)  # warms the cache with the shared prefix
    rest = llm.generate(ps[1:], params)
    assert [o.token_ids for o in first + rest] == [o.token_ids for o in ref]
    assert llm.block_manager.prefix_hit_rate > 0.5
    llm.block_manager.check_invariants()


def test_preemption_under_memory_pressure_is_exact(our_model, prompts, hf_greedy, caplog):
    """A tiny pool forces preempt-and-recompute; tokens must not change."""
    n = 16
    llm = make_llm(our_model, num_blocks=24, block_size=8, max_num_seqs=16)
    with caplog.at_level("INFO", logger="specdecode.scheduler"):
        outs = llm.generate(prompts[:n], SamplingParams(max_tokens=len(hf_greedy[0]), **GREEDY))
    assert llm.scheduler.num_preemptions > 0
    assert "preempted" in caplog.text
    for i, (o, ref) in enumerate(zip(outs, hf_greedy[:n])):
        assert o.token_ids == ref, f"prompt {i}"
    assert llm.block_manager.num_free == llm.num_blocks


def test_request_too_large_raises(our_model):
    llm = make_llm(our_model, num_blocks=2, block_size=4)
    llm.add_request(list(range(20)), SamplingParams(max_tokens=2))
    with pytest.raises(RuntimeError, match="blocks"):
        llm.step()


def test_sampling_is_seeded(our_model, prompts):
    params = SamplingParams(temperature=0.8, top_p=0.9, max_tokens=20, ignore_eos=True)
    a = make_llm(our_model, seed=3).generate(prompts[:4], params)
    b = make_llm(our_model, seed=3).generate(prompts[:4], params)
    c = make_llm(our_model, seed=4).generate(prompts[:4], params)
    assert [o.token_ids for o in a] == [o.token_ids for o in b]
    assert [o.token_ids for o in a] != [o.token_ids for o in c]


def test_metrics_are_recorded(our_model, prompts):
    out = make_llm(our_model).generate(prompts[:2], SamplingParams(max_tokens=8, **GREEDY))[0]
    m = out.metrics
    assert m["output_tokens"] == 8 and m["ttft"] > 0 and m["e2e"] >= m["ttft"] and len(m["itl"]) == 7


def test_logprobs_for_distillation(our_model, prompts):
    llm = make_llm(our_model)
    sid = llm.add_request(
        prompts[0], SamplingParams(temperature=1.0, max_tokens=5, ignore_eos=True, logprobs=20)
    )
    while llm.has_unfinished():
        llm.step()
    s = llm.pop_finished(sid)
    assert len(s.topk_ids) == 5 and len(s.topk_ids[0]) == 20
    # the sampled token was drawn from this distribution; top-20 of a 320 vocab must be sorted
    lp = torch.tensor(s.topk_logprobs[0])
    assert torch.all(lp[:-1] >= lp[1:]) and lp.exp().sum() <= 1.0 + 1e-5


def test_emissions_and_per_token_itl():
    from specdecode.engine.llm import emissions, per_token_itl

    t = [0.0, 1.0, 1.0, 1.0, 2.0]  # first token, then 3 tokens at once, then 1
    assert emissions(t) == [(0.0, 1), (1.0, 3), (2.0, 1)]
    assert per_token_itl(t) == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1.0])
