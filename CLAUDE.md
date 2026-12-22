# CLAUDE.md: working on SpecDecode

Context for Claude Code sessions on any machine. Read `docs/HANDOFF.md` first (where things stand),
then `docs/PLAN.md` (what's next) and `docs/REVIEW.md` (why the plan looks the way it does).

## What this is
A from-scratch LLM inference engine (Qwen3 family) with paged KV, prefix caching, continuous batching and
speculative decoding, plus benchmarks. The research question: can a roofline model predict where
speculative decoding stops paying off on a given GPU, and how far do a cheap trained draft and an adaptive
controller move that point?

## Commands
```bash
source .venv/bin/activate                       # created by scripts/setup_env.sh
pytest                                          # CPU suite (~1-2 min, no downloads); excludes -m gpu
SPECDECODE_TARGET=models/Qwen3-1.7B SPECDECODE_DRAFT=models/Qwen3-0.6B pytest -m gpu -v   # GPU + real weights
ruff check . && ruff format --check .           # lint (CI runs both)
```

## Rules that matter
- **Correctness first.** Greedy output must stay token-exact with Hugging Face (`tests/test_engine.py`,
  `tests/test_speculative.py`, `tests/test_gpu_real.py`). Any speed-up that changes tokens is a bug.
  Speculative sampling must pass the chi-square distribution test, and the broken variant must fail it.
- **Benchmark rules** (see README "Benchmark rules"): real prompts for anything speculative
  (`--allow-synthetic` only for smoke tests), natural stopping (`--ignore-eos` only for engine-only
  timing or the regression gate), per-token latency (ITL/TPOT, never raw emission gaps), one JSON per run
  in `bench_results/`, plots only from those JSON files.
- **Don't publish speculation numbers until the Phase 1 roofline gate passes** (`docs/PLAN.md`):
  batch-1 decode ≥ 65% of the weight-read floor, host overhead < 10% of a step at batch 32.
- Every results table names its GPU. Record numbers from the RTX 4090 and the RTX 4060 Laptop separately.
- Keep the gather-based attention path as the test reference when adding faster kernels.

## Layout
`specdecode/engine` (model, loader, kv_cache, scheduler, runner, sampler, speculative, llm),
`specdecode/kernels`, `specdecode/quant`, `specdecode/draft_training`, `specdecode/server`,
`specdecode/bench`, `tests/`, `scripts/`, `docs/`.

## Git
Work on a branch and open a pull request into `main`. Never commit `models/`, `data/`, `checkpoints/`
(they're in `.gitignore`). Do commit result JSON from real runs in `bench_results/`.
