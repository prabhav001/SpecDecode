"""Step 2: speculative decoding.

* greedy speculation is token-exact with HF (random draft => rejections everywhere;
  target-as-draft => everything accepted; a hook forces rejections at each position)
* rejection sampling leaves the output distribution unchanged (chi-square test),
  and the deliberately broken version (no residual) is caught by the same test
* caches roll back correctly: no leaked blocks, exact under preemption
"""

import collections

import numpy as np
import pytest
import torch
from scipy.stats import chi2_contingency, chisquare

from specdecode.engine import LLM, SamplingParams
from specdecode.engine.speculative import batched_verify, expected_tokens_per_step, verify

GREEDY = dict(temperature=0.0, ignore_eos=True)


def make_llm(model, draft, **kw):
    kw.setdefault("num_blocks", 1024)
    kw.setdefault("block_size", 16)
    return LLM(model, draft, dtype="fp32", device="cpu", **kw)


# --------------------------------------------------------------------- greedy, exact
@pytest.mark.parametrize("gamma", [1, 2, 4, 7])
def test_greedy_spec_token_exact_random_draft(our_model, our_draft, prompts, hf_greedy, gamma):
    llm = make_llm(our_model, our_draft, num_speculative_tokens=gamma)
    outs = llm.generate(prompts, SamplingParams(max_tokens=len(hf_greedy[0]), **GREEDY))
    for i, (o, ref) in enumerate(zip(outs, hf_greedy)):
        assert o.token_ids == ref, f"prompt {i}"
    st = llm.spec.stats()
    assert st["accept_hist"][0] > 0  # rejections really happened
    assert llm.block_manager.num_free == llm.num_blocks
    llm.block_manager.check_invariants()


def test_greedy_spec_target_as_draft_accepts_everything(our_model, prompts, hf_greedy):
    gamma = 4
    llm = make_llm(our_model, our_model, num_speculative_tokens=gamma)
    outs = llm.generate(prompts[:10], SamplingParams(max_tokens=len(hf_greedy[0]), **GREEDY))
    assert [o.token_ids for o in outs] == hf_greedy[:10]
    st = llm.spec.stats()
    assert st["alpha"] == 1.0
    # every step except possibly the last (cut by max_tokens) yields gamma + 1 tokens
    assert st["measured_tokens_per_step"] > gamma


@pytest.mark.parametrize("reject_at", [0, 1, 2, 3])
def test_forced_rejection_at_every_position(our_model, prompts, hf_greedy, reject_at):
    """Target-as-draft accepts all; the hook corrupts draft token j -> rejection exactly at j."""
    gamma = 4
    llm = make_llm(our_model, our_model, num_speculative_tokens=gamma)
    V = our_model.cfg.vocab_size

    def hook(j, tok):
        return (tok + 1) % V if j == reject_at else tok

    llm.spec.draft_token_hook = hook
    outs = llm.generate(prompts[:10], SamplingParams(max_tokens=len(hf_greedy[0]), **GREEDY))
    assert [o.token_ids for o in outs] == hf_greedy[:10]
    hist = llm.spec.stats()["accept_hist"]
    assert hist[reject_at] > 0 and sum(hist[reject_at + 1 :]) == 0
    assert llm.block_manager.num_free == llm.num_blocks
    llm.block_manager.check_invariants()


def test_spec_with_preemption_is_exact(our_model, our_draft, prompts, hf_greedy):
    n = 12
    llm = make_llm(our_model, our_draft, num_blocks=26, block_size=8, num_speculative_tokens=3)
    outs = llm.generate(prompts[:n], SamplingParams(max_tokens=len(hf_greedy[0]), **GREEDY))
    assert llm.scheduler.num_preemptions > 0
    assert [o.token_ids for o in outs] == hf_greedy[:n]
    assert llm.block_manager.num_free == llm.num_blocks


def test_spec_with_prefix_cache_is_exact(our_model, our_draft, prompts, hf_greedy):
    llm = make_llm(our_model, our_draft, num_speculative_tokens=3)
    params = SamplingParams(max_tokens=len(hf_greedy[0]), **GREEDY)
    first = llm.generate(prompts[:5], params)
    again = llm.generate(prompts[:5], params)  # prompts now hit cached blocks (target AND draft)
    assert [o.token_ids for o in first] == hf_greedy[:5] == [o.token_ids for o in again]
    assert llm.block_manager.prefix_hit_tokens > 0


def test_mixed_greedy_and_sampled_batch(our_model, our_draft, prompts, hf_greedy):
    llm = make_llm(our_model, our_draft, num_speculative_tokens=3)
    n = len(hf_greedy[0])
    params = [
        SamplingParams(max_tokens=n, **GREEDY)
        if i % 2 == 0
        else SamplingParams(temperature=1.0, max_tokens=n, ignore_eos=True)
        for i in range(10)
    ]
    outs = llm.generate(prompts[:10], params)
    for i in range(0, 10, 2):
        assert outs[i].token_ids == hf_greedy[i]  # greedy rows stay exact inside a sampled batch


# ------------------------------------------------------- the verification rule itself
def _random_dists(g, V, seed):
    gen = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(g + 1, V, generator=gen) * 2, -1)
    q = torch.softmax(torch.randn(g, V, generator=gen) * 2, -1)
    return p, q


@pytest.mark.parametrize("fn", ["batched", "reference"])
@pytest.mark.parametrize("broken", [False, True])
def test_verify_rule_first_token_distribution(fn, broken):
    """With position-independent p and q, the first emitted token must follow p[0]."""
    g, V = 3, 12
    N = 200_000 if fn == "batched" else 20_000
    p, q = _random_dists(g, V, seed=0)
    gen = torch.Generator().manual_seed(1)
    draft = torch.stack([torch.multinomial(q[j], N, replacement=True, generator=gen) for j in range(g)], 1)
    if fn == "batched":
        n_acc, nxt = batched_verify(draft, q.expand(N, g, V), p.expand(N, g + 1, V), gen, residual=not broken)
        first = torch.where(n_acc > 0, draft[:, 0], nxt)
    else:
        first = torch.tensor([verify(draft[i], q, p, gen, residual=not broken)[0] for i in range(N)])
    counts = torch.bincount(first, minlength=V).numpy()
    expected = p[0].double().numpy()
    pval = chisquare(counts, expected / expected.sum() * counts.sum()).pvalue
    if broken:
        assert pval < 1e-6
    else:
        assert pval > 0.01


def test_batched_verify_agrees_with_greedy_rule():
    B, g, V = 64, 4, 10
    gen = torch.Generator().manual_seed(0)
    tgt = torch.randint(0, V, (B, g + 1), generator=gen)
    draft = torch.where(
        torch.rand(B, g, generator=gen) < 0.6, tgt[:, :g], torch.randint(0, V, (B, g), generator=gen)
    )
    onehot = lambda t: torch.nn.functional.one_hot(t, V).float()
    n_acc, nxt = batched_verify(draft, onehot(draft), onehot(tgt), gen)
    match = (draft == tgt[:, :g]).long().cumprod(-1).sum(-1)
    assert torch.equal(n_acc, match)
    assert torch.equal(nxt, tgt.gather(1, match[:, None]).squeeze(1))


def test_expected_tokens_formula():
    assert expected_tokens_per_step(0.0, 4) == 1.0
    assert expected_tokens_per_step(1.0, 4) == 5.0
    a, g = 0.7, 4
    assert abs(expected_tokens_per_step(a, g) - sum(a**i for i in range(g + 1))) < 1e-12


# ----------------------------------------------------------- end-to-end distribution
def _pair_counts(model, draft, gamma, n, residual=True, seed=0):
    prompt = list(range(10, 30))
    llm = make_llm(
        model,
        draft,
        num_blocks=n * 3 // 16 + 256,
        max_num_seqs=2000,
        num_speculative_tokens=gamma,
        seed=seed,
        spec_residual=residual,
    )
    # 3 tokens: the first comes from prefill (plain sampling); tokens 2 and 3 go through speculation
    outs = llm.generate([prompt] * n, SamplingParams(temperature=1.0, max_tokens=3, ignore_eos=True))
    return collections.Counter(tuple(o.token_ids[1:3]) for o in outs), llm


def _homogeneity_pvalue(c1, c2, top=50):
    keys = [k for k, _ in (c1 + c2).most_common(top)]
    row = lambda c: [c[k] for k in keys] + [sum(c.values()) - sum(c[k] for k in keys)]
    return chi2_contingency(np.array([row(c1), row(c2)])).pvalue


@pytest.mark.parametrize("gamma", [1, 3])
def test_spec_sampling_preserves_distribution(our_model, our_draft, gamma):
    """The guide's test: 20,000 plain vs 20,000 speculative samples, chi-square homogeneity."""
    n = 20_000
    plain, _ = _pair_counts(our_model, None, 0, n, seed=1)
    spec, llm = _pair_counts(our_model, our_draft, gamma, n, seed=2)
    assert llm.spec.stats()["accept_hist"][0] > 1000  # plenty of rejections exercised
    assert _homogeneity_pvalue(plain, spec) > 0.01


def test_broken_spec_sampling_is_caught(our_model, our_draft):
    """Same test, residual step skipped: it must fail loudly."""
    n = 20_000
    plain, _ = _pair_counts(our_model, None, 0, n, seed=1)
    broken, _ = _pair_counts(our_model, our_draft, 3, n, residual=False, seed=2)
    assert _homogeneity_pvalue(plain, broken) < 1e-6


def test_measured_tokens_per_step_matches_theory(our_model, our_draft, prompts):
    llm = make_llm(our_model, our_draft, num_speculative_tokens=4, max_num_seqs=64)
    llm.generate(prompts * 4, SamplingParams(temperature=1.0, max_tokens=32, ignore_eos=True))
    st = llm.spec.stats()
    # i.i.d. acceptance is an approximation; on this toy pair it holds within ~10%
    assert (
        abs(st["measured_tokens_per_step"] - st["predicted_tokens_per_step"])
        / st["predicted_tokens_per_step"]
        < 0.1
    )


def test_per_token_itl_is_not_emission_gap(our_model):
    """All drafts accepted -> 5 tokens per emission. Per-token ITL must average to TPOT, while the
    raw emission gaps are ~5x larger (the bug: reporting those as ITL penalised speculation)."""
    llm = make_llm(our_model, our_model, num_speculative_tokens=4)
    m = llm.generate([list(range(10, 40))], SamplingParams(max_tokens=64, **GREEDY))[0].metrics
    assert len(m["itl"]) == m["output_tokens"] - 1
    assert sum(m["itl"]) / len(m["itl"]) == pytest.approx(m["tpot"], rel=1e-9)
    assert m["tokens_per_emission"] > 4
    assert len(m["emission_gaps"]) < len(m["itl"]) / 4
