# SpecDecode: the plan (revised after the critical review)

The original plan followed the *SpecDecode Build Guide* step by step. [`REVIEW.md`](REVIEW.md) found that,
as written, it would produce a crossover number that mostly measures our engine's overhead, using a
draft/target pair that favours a negative result, on a question already answered at H100 scale. This
version keeps everything already built and reorders the work so the result is credible and new.

## The question, sharpened

> **Can we predict, from a roofline model, the batch size and context length at which speculative
> decoding stops paying off on a given GPU, and does a cheap trained draft plus an adaptive controller
> move that boundary?**

What this adds to existing work (SpecDecode-Bench, TurboSpec, SPEED-Bench): a *predictive* model checked
on consumer GPUs (where the boundary falls much earlier than on an H100), our own engine with vLLM as the
control, context length as a second axis, and a draft trained for low cost rather than only high acceptance.

Legend: ✅ done and tested on CPU · 🟡 code written, needs a GPU run · ⬜ to do

---

## What already exists

| Area | Status |
|---|---|
| Qwen3 model, safetensors loader, contiguous + paged KV, continuous batching, prefix caching, preemption | ✅ token-exact vs Hugging Face in every mode (tiny random models, fp32) |
| Speculative decoding (draft model, chain, fixed γ): greedy + rejection sampling, cache rollback | ✅ exact under forced rejections, preemption and prefix hits |
| Distribution test (20k vs 20k chi-square) and its deliberately broken run | ✅ p > 0.01 correct; p < 1e-6 broken |
| Draft distillation pipeline (engine-generated top-20 soft labels, LoRA/full fine-tune) | ✅ α 0.34 → 0.43 on toys |
| Fused add+RMSNorm Triton kernel; INT8/INT4 weight-only quantization | ✅ correctness (interpreter); 🟡 GPU speed |
| OpenAI-compatible streaming server, Prometheus metrics | ✅ |
| Benchmarks: offline, online (Poisson), speculation sweep, prefix, distribution, regression gate, plots | ✅ smoke-tested; 🟡 real numbers |
| CPU CI (91 tests + lint) | ✅ |

## Phase 0: measurement fixes ✅ done

All three biases from the review are fixed and covered by tests:

- **Natural stopping by default.** `--max-tokens` is only a cap; `--ignore-eos` is an explicit opt-in. The HF
  baseline counts tokens up to EOS. Engines are compared by token throughput.
- **Real prompts for speculation.** Speculative benchmarks refuse random-token prompts unless
  `--allow-synthetic` is passed. Every result JSON records `workload`, and plots mark synthetic data.
- **Per-token latency.** ITL divides each emission's gap among the tokens it delivered; raw gaps are
  reported as `emission_gaps`. Online TPOT uses the server-reported token count (`include_usage`), and
  goodput is based on TTFT + TPOT.

---

## Phase 1: make the engine credible ⬜ (the most important phase)

No speculation results are published until this phase's exit criterion holds.

1. **Profile first.** Run `torch.profiler` / `nsys` on one decode step and one speculative step at batch 1
   and 32. Record host time, kernel time and the number of launches.
2. **Check the SDPA backend** for padded prefill with mask + GQA on CUDA. If it falls back to the math
   kernel, switch prefill to per-sequence or variable-length attention (FlashAttention varlen or
   FlashInfer) before anything else; it's an out-of-memory risk on 8 GB.
3. **CUDA graphs** for target decode, draft decode and the verify pass, captured at fixed batch sizes
   (1, 2, 4, 8, 16, 32, …), with persistent input buffers.
4. **Metadata on the GPU, built incrementally.** Keep block tables and slot mappings in GPU tensors updated
   in place; no per-token Python loops. Remove the per-pass `.tolist()` syncs (draft tokens stay on the
   GPU between draft passes).
5. **A paged decode-attention kernel** (Triton) that reads blocks in place, replacing the gather. Keep the
   gather as the test reference. FlashInfer as an optional backend gives a production-quality comparison.
6. **Scheduler:** chunked prefill (needed before any online benchmark), and a free-block watermark plus
   re-admission hysteresis so preempted requests don't churn.

**Exit criterion (roofline gate):** batch-1 decode for the target reaches ≥ 65% of the weight-read
floor (achieved bandwidth = weight bytes ÷ step time), host overhead is < 10% of a decode step at
batch 32, and the existing token-exactness tests still pass. Every benchmark JSON reports achieved
bandwidth and the time breakdown.

## Phase 2: control experiment and prediction ⬜

1. **Measure the GPU, don't assume it:** memory bandwidth (large copy) and matmul throughput
   (a bf16 GEMM sweep), giving the balance point in FLOP/byte. Laptop clocks depend on the power limit,
   so measure on the machine itself.
2. **Measure c** (draft pass time ÷ target pass time) at each batch size, after Phase 1.
3. **Write down the predicted crossover before measuring:** use the speed-up formula with a step-time
   model t(batch, tokens per sequence, context), from roofline (weights + KV bytes vs FLOPs), and commit
   the prediction.
4. **Run vLLM** with the same target, draft and prompts on the same GPU. Its crossover is the control.
   If ours and vLLM's disagree, explain why before going on.

**Exit:** predicted vs measured crossover, for our engine and for vLLM, on one GPU.

## Phase 3: drafters ⬜

| Drafter | Why | Notes |
|---|---|---|
| Draft model (Qwen3-0.6B), off-the-shelf | baseline; done | expected c ≈ 0.35–0.6, so likely ≤ 1× on a 1.7B target |
| **n-gram / prompt lookup** | c ≈ 0, no extra GPU memory; strong on code editing and repetitive text | proposals are deterministic (one-hot q); the existing rejection sampler handles it |
| **Trained cheap draft**: an EAGLE-style single-layer chain head on the target's hidden states, *or* a shallow draft (first few layers of 0.6B + head) | attacks c directly; chain EAGLE needs no tree attention | train with an acceptance-aligned loss (TVD, or a TVD/KL mix; DistillSpec); train at the temperature you benchmark; consider a reduced draft vocabulary |
| Distilled 0.6B (existing pipeline) | shows what distillation alone buys | keep, but it's no longer the headline |

For every drafter report α, c, predicted and measured speed-up, acceptance **per token position and per
request**, and α per category (code, chat, maths).

## Phase 4: the benchmark grid ⬜

- **Axes:** batch size {1, 2, 4, 8, 16, 32, 64} × context length {short ~512, ~2k, ~8k where it fits} ×
  workload {ShareGPT chat, InstructCoder code-editing, GSM8K maths, CNN/DM summarisation} × γ {1, 2, 4, 6}.
  Optionally SPEED-Bench's qualitative split for category diversity.
- **Equal-memory comparison:** report speed-up at the *same KV budget*, not only the same batch, since the
  draft's KV halves capacity on 8 GB. Report preemptions.
- **Time breakdown per step** (draft / verify / sampling / host overhead) and achieved bandwidth in every result.
- **Variance protocol (laptop):** interleave configurations within a session; ≥ 5 runs; record clocks,
  power and temperature (already in the JSON) and discard throttled runs by a rule decided in advance;
  report p50/p95.

## Phase 5: adaptive controller ⬜

- **Oracle upper bound** from logs: run with a large γ, record the accepted length at each step, and
  simulate "propose exactly what will be accepted" (as SpecDecode-Bench does).
- **Controller:** choose γ per step from batch size and recent acceptance (including γ = 0 above the
  crossover); optionally pick between n-gram and the draft per request.
- **Exit:** controller vs best fixed γ vs oracle across the grid; it must never be slower than plain
  decoding by more than noise.

## Phase 6: write-up ⬜

README built around the prediction: predicted vs measured crossover surfaces (ours and vLLM), the drafter
table with c and α, the controller result, the correctness section (already strong), and an honest gap
analysis against vLLM. Cite SpecDecode-Bench, SPEED-Bench, TurboSpec and MagicDec.

---

## Deprioritised (kept, but not on the critical path)

- **INT8/INT4 weight-only quantization:** dequantising in PyTorch only gives perplexity numbers. Revisit only
  if re-aimed: an FP8/INT4 target to fit Qwen3-4B in 8 GB (needs a fused matmul kernel), or a quantised
  target as its own draft.
- **Fused RMSNorm kernel:** done; benchmark it, but expect a small end-to-end effect.
- **Medusa / tree verification:** SpecDecode-Bench found trees help only at batch 1 and fall below 1× by
  batch 64.
- **Self-hosted GPU CI:** run `python -m specdecode.bench.check` by hand before performance changes.

---

## Machines

| Machine | Use |
|---|---|
| **Laptop without GPU** | Phase 1 scheduler work (chunked prefill, watermark), metadata refactor, CPU tests, n-gram drafter, controller simulation on logged data, write-up |
| **RTX 4090 (24 GB), now available: main GPU** | GPU correctness tests, profiling, CUDA graphs, kernels, vLLM control, all headline measurements. Main target **Qwen3-4B** + Qwen3-0.6B draft (~9 GB of weights; ~11 GB of KV ≈ 45k tokens at 256 KiB/token), with Qwen3-1.7B as a second point |
| **RTX 4060 Laptop (8 GB)** | Second GPU for checking the prediction (a different memory-bandwidth/compute balance is a real test of the model). Target Qwen3-1.7B. Each table names its GPU |

Memory (bf16, from the model configs; check `config.json`): Qwen3-0.6B ~1.2 GB weights, 112 KiB KV per
token; Qwen3-1.7B ~3.4 GB, 112 KiB; Qwen3-4B ~8 GB, 144 KiB (36 layers). Target + draft on 8 GB leaves
~2 GB of KV: about 9k tokens in total.

Software: use **WSL2 (Ubuntu)** on Windows (Triton, vLLM and FlashInfer are Linux-only). RTX 50xx needs a
CUDA 12.8+ PyTorch build (`CUDA=cu128 bash scripts/setup_env.sh`).

## Runbook (current)

```bash
bash scripts/setup_env.sh && source .venv/bin/activate && pytest
bash scripts/download_models.sh
SPECDECODE_TARGET=models/Qwen3-1.7B SPECDECODE_DRAFT=models/Qwen3-0.6B pytest -m gpu -v
python -m specdecode.bench.workloads build --out data/bench_prompts.jsonl --n 200 --seed 0
```

`scripts/run_all_benchmarks.sh` runs today's benchmarks; treat its speculation numbers as **pre-Phase-1
baselines**, not results. All speculative benchmarks need `--prompts`.

## Timeline (part-time, realistic)

| Weeks | Phase |
|---|---|
| 1 | 4090 setup (WSL2); GPU tests on real weights; profiling; SDPA backend check (Phase 1.1–1.2); see `docs/HANDOFF.md` |
| 2–3 | CUDA graphs, GPU-side metadata, sync removal, chunked prefill, watermark (Phase 1.3–1.6) |
| 4 | Paged decode kernel; roofline gate; GPU measurement; c; written prediction; vLLM control (Phase 1.5, 2) |
| 5–6 | n-gram drafter; trained cheap draft (Phase 3) |
| 7 | Benchmark grid (Phase 4) |
| 8 | Controller + oracle (Phase 5); write-up (Phase 6) |

## Risks

- **Phase 1 takes longer than planned.** Fallback: FlashInfer as the attention backend plus CUDA graphs
  gets most of the way; our own kernel becomes the stretch goal.
- **Speculation loses everywhere on the 4060 with the 0.6B draft.** That is a valid, explainable result
  *if* Phase 1 passed; the n-gram and cheap-head drafters are the counterpoint.
- **WSL2 / laptop variance** blurs 5% differences: use the variance protocol and don't claim differences
  smaller than the run-to-run spread.

*Unverified figures:* Qwen3 sizes and KV maths are from the model configs as remembered; GPU bandwidths are
vendor figures; the 40–80 tokens-per-pass balance point for the 4060 is a rough estimate to be replaced
by Phase 2.1 measurements.
