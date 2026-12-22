# Handoff: where SpecDecode stands (2026-12-22)

Written so work can continue on another machine (the RTX 4090 PC) or in a new session without the
original conversation. Read this, then `docs/PLAN.md`.

## Done so far

1. **Built all six steps of the build guide** (the guide itself is a Claude Doc, "SpecDecode Build Guide";
   `docs/PLAN.md` has its content as a checklist):
   - engine: Qwen3 model + safetensors loader, contiguous and paged KV cache, continuous batching,
     prefix caching, preemption;
   - speculative decoding: draft model, chain, greedy + rejection sampling, cache rollback;
   - draft distillation pipeline; fused add+RMSNorm Triton kernel; INT8/INT4 weight-only quantization;
   - OpenAI-compatible streaming server; offline/online/speculation/prefix benchmarks; regression gate; CPU CI.
2. **Tested on CPU only** (91 tests) against tiny random-weight Qwen3 checkpoints, with Hugging Face as the
   reference. **Nothing has run on a GPU or on real weights yet.**
3. **Read the related work** (SpecDecode-Bench / "Performance or Illusion?", SPEED-Bench, TurboSpec, MagicDec,
   EAGLE-3, SuffixDecoding). Main lessons: speed-up falls with batch size; a draft that costs a large share
   of a target pass (Qwen3-0.6B vs 1.7B) kills the gain; random-token prompts overstate speed-ups; trees
   help only at batch 1; verification dominates step time.
4. **Critical review** (`docs/REVIEW.md`), then **fixed three benchmark biases**: per-token latency,
   natural stopping, real prompts required for speculation.
5. **Rewrote the plan** (`docs/PLAN.md`) around a roofline-gated, predictive question.

## Next steps on the RTX 4090 PC (in order)

1. Set up (Windows: do this inside **WSL2 Ubuntu**; Triton, vLLM and FlashInfer are Linux-only):
   ```bash
   git clone -b claude/affectionate-bardeen-m1pqif https://github.com/prabhav001/SpecDecode
   cd SpecDecode
   CUDA=cu128 bash scripts/setup_env.sh && source .venv/bin/activate   # cu12x is fine on a 4090
   pytest                                   # CPU suite must pass first
   bash scripts/download_models.sh 4B       # Qwen3-0.6B, 1.7B and 4B into ./models
   ```
2. GPU correctness on real weights:
   `SPECDECODE_TARGET=models/Qwen3-4B SPECDECODE_DRAFT=models/Qwen3-0.6B pytest -m gpu -v`
   (repeat with `models/Qwen3-1.7B`). Fix any failure before anything else.
3. **Phase 1.1–1.2 of the plan:** profile one decode step and one speculative step at batch 1 and 32
   (`torch.profiler` or `nsys`). Check which SDPA backend batched prefill uses (the out-of-memory risk
   described in REVIEW problem 5).
4. Record **pre-optimisation baselines** with `scripts/run_all_benchmarks.sh` (labelled as such, not
   results), then start the Phase 1 engine work.

**Why Phase 1 matters even more on the 4090:** its memory bandwidth is about 1 TB/s, so a Qwen3-1.7B decode
step can be as short as about 3.4 ms (3.4 GB ÷ 1008 GB/s), and Qwen3-4B about 8 ms. Today's Python
setup alone costs about 0.6 ms per pass at batch 32, before kernel-launch overhead, so on this GPU the
host side dominates even sooner than on the laptop.

## Open decisions
- Target model on the 4090: **Qwen3-4B** (fits easily with the 0.6B draft) as the main target, with 1.7B as
  a second point. Decide before Phase 2's written prediction.
- Whether the RTX 4060 Laptop becomes a second GPU for checking the prediction (recommended: a
  different balance point is a real test of the model).

## Where everything is
| What | Where |
|---|---|
| Plan, phases, exit criteria | `docs/PLAN.md` |
| Critical review + sources | `docs/REVIEW.md` |
| Interview prep, resume bullets | `docs/INTERVIEW.md` |
| Instructions for Claude Code sessions | `CLAUDE.md` |
| Benchmark results (once runs exist) | `bench_results/*.json` |
