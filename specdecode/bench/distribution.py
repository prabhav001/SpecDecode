"""Distribution test on real models, with its deliberate-failure run (for the README).

    python -m specdecode.bench.distribution --model models/Qwen3-1.7B --draft models/Qwen3-0.6B \
        --prompt "The capital of France is" --n 20000

Fixed prompt, temperature 1.0: draw n samples with plain sampling and n with
speculation; bin tokens 2-3 of each sample (both produced by the speculative path;
token 1 comes from prefill) by pair, top 50 pairs + "other", chi-square test of
homogeneity. Then repeat with the residual step skipped: that run must fail.
"""

from __future__ import annotations

import argparse
import collections

import numpy as np
from scipy.stats import chi2_contingency

from specdecode.engine import LLM, SamplingParams, load_model

from .common import device_of, write_result


def pair_counts(target, draft, prompt_ids, n, gamma, residual=True, seed=0, temperature=1.0, **kw):
    llm = LLM(target, draft, num_speculative_tokens=gamma, seed=seed, spec_residual=residual, **kw)
    # exactly 3 tokens per sample in both arms: this tests the sampler, not speed, and both
    # arms are forced identically, so ignore_eos cannot bias the comparison
    params = SamplingParams(temperature=temperature, max_tokens=3, ignore_eos=True)
    counts: collections.Counter = collections.Counter()
    chunk = 2000
    for s in range(0, n, chunk):
        outs = llm.generate([prompt_ids] * min(chunk, n - s), params, decode=False)
        counts.update(tuple(o.token_ids[1:3]) for o in outs)
    return counts, (llm.spec.stats() if llm.spec else None)


def homogeneity(c1, c2, top: int = 50) -> dict:
    keys = [k for k, _ in (c1 + c2).most_common(top)]
    row = lambda c: [c[k] for k in keys] + [sum(c.values()) - sum(c[k] for k in keys)]
    chi2, p, dof, _ = chi2_contingency(np.array([row(c1), row(c2)]))
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--prompt", default="Write a short story about a robot who learns to paint.")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from specdecode.engine.llm import _resolve_dtype

    dt, dev = _resolve_dtype(args.dtype), device_of(args)
    target, draft = load_model(args.model, dt, dev), load_model(args.draft, dt, dev)
    from transformers import AutoTokenizer

    ids = AutoTokenizer.from_pretrained(args.model).apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True, tokenize=True
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    kw = dict(dtype=dt, device=dev, max_num_seqs=2000, temperature=args.temperature)
    plain, _ = pair_counts(target, None, ids, args.n, 0, seed=1, **kw)
    spec, st = pair_counts(target, draft, ids, args.n, args.gamma, seed=2, **kw)
    broken, st_b = pair_counts(target, draft, ids, args.n, args.gamma, residual=False, seed=3, **kw)
    res = {
        "correct": homogeneity(plain, spec),
        "broken_no_residual": homogeneity(plain, broken),
        "spec_stats": st,
        "broken_spec_stats": st_b,
        "distinct_pairs": len(plain + spec),
    }
    print(f"correct speculative sampling: p = {res['correct']['p_value']:.4f} (expect > 0.01)")
    print(f"broken (no residual):         p = {res['broken_no_residual']['p_value']:.2e} (expect < 0.01)")
    return write_result("distribution", args, res, args.out)


if __name__ == "__main__":
    main()
