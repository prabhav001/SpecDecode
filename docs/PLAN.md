# SpecDecode: the complete plan and where it stands

Source: the *SpecDecode Build Guide*. This file turns the guide into a checklist, records
what is already built and tested, and says which of your machines does which part.

**The question the project answers:** at what batch size does speculative decoding stop paying off,
on one GPU, with a draft you trained yourself?

Legend: ✅ built and tested (CPU, tiny random-weight Qwen3 models vs Hugging Face) ·
🟡 code written, needs a GPU run with real weights to produce the number · ⬜ not started (stretch)

---

## 1. Status against the guide

### Step 1: the engine core

| Item | Status | Where |
|---|---|---|
| Qwen3 transformer (RoPE, RMSNorm, GQA, q/k-norm, SwiGLU, tied/untied head) | ✅ logits match HF exactly in fp32, < 1e-2 in bf16 | `engine/model.py` |
| safetensors loader (sharded, straight to device/dtype, no HF modelling code) | ✅ | `engine/loader.py` |
| No-cache reference loop + contiguous KV cache | ✅ 50 prompts × 64 greedy tokens identical to `generate` | `engine/reference.py`, `engine/attention.py` |
| Continuous batching (waiting/running/finished; admit + retire every step) | ✅ token-exact, random arrival times included | `engine/scheduler.py`, `engine/llm.py` |
| Paged KV (block allocator, block tables, PyTorch gather + SDPA) | ✅ exact at block sizes 1/4/16, no leaked blocks | `engine/kv_cache.py`, `engine/runner.py` |
| Prefix caching (chain hash, ref counts, LRU eviction, collision check) | ✅ unit tests + exact with hits | `engine/kv_cache.py` |
| Preemption (newest first, recompute, logged) | ✅ exact under a tiny pool | `engine/scheduler.py` |
| Token-exact on the **real** model, single/batched/paged | 🟡 `pytest -m gpu` (`tests/test_gpu_real.py`) | |
| Throughput at batch 1/8/32 vs HF | 🟡 `bench/offline.py` | |
| Prefix-cache hit rate + TTFT gain (1,000-token shared prefix) | 🟡 `bench/prefix.py` | |
| Chunked prefill (mix prefill and decode in one pass) | ⬜ stretch | |

### Step 2: speculative decoding

| Item | Status | Where |
|---|---|---|
| Greedy verification, token-exact | ✅ γ = 1, 2, 4, 7 with a random draft (rejections everywhere) | `engine/speculative.py` |
| Cache rollback for draft and target (shared block manager, per-sequence lengths) | ✅ forced rejection at every position, preemption + prefix cache under speculation | |
| Rejection sampling (batched, per-sequence accept lengths, top-p/temperature applied to both) | ✅ | |
| Distribution test: 20,000 vs 20,000, chi-square homogeneity | ✅ p > 0.01 (γ = 1, 3); broken version (no residual) p < 1e-6 | `tests/test_speculative.py` |
| Same test on real models, recorded for the README | 🟡 `bench/distribution.py` | |
| Measured vs predicted tokens per pass, (1 − α^(γ+1)) / (1 − α) | ✅ logic (within 10% on toys); 🟡 real numbers for γ = 2, 4, 6, 8 | `bench/spec_sweep.py` |
| Speed-up vs batch size and the crossover | 🟡 `bench/spec_sweep.py` + `bench/plots.py` | |

### Step 3: train the draft (Route A: distillation)

| Item | Status | Where |
|---|---|---|
| Data generation **with our own engine**, top-20 ids + log-probs per position, disjoint from benchmark prompts | ✅ | `draft_training/generate_data.py`, `bench/workloads.py` |
| Forward-KL on target top-k + small CE; LoRA or full FT; chunked LM-head loss; grad checkpointing | ✅ | `draft_training/{loss,lora,train}.py` |
| End-to-end: distil → α rises on held-out prompts | ✅ on toys α 0.34 → 0.43 (full FT) | `tests/test_draft_training.py` |
| Real run: 20k–50k prompts, Qwen3-1.7B target, 0.6B draft | 🟡 a few GPU-hours (estimate) | |
| Drafts table (α, tokens/pass at γ = 4, speed-up at batch 1 and 32), α per category | 🟡 `draft_training/eval_acceptance.py` | |
| Route B: Medusa heads + tree attention | ⬜ only if Route A finishes early | |

### Step 4: Triton kernel and quantization

| Item | Status | Where |
|---|---|---|
| Fused residual-add + RMSNorm Triton kernel (rounding identical to the reference) | ✅ correct in Triton's interpreter (fp32/fp16, residual bit-exact); 🟡 bf16 + speed on GPU | `kernels/rmsnorm.py` |
| Kernel vs eager vs `torch.compile`, bandwidth as % of peak | 🟡 `kernels/bench_rmsnorm.py` | |
| INT8 per-channel and INT4 group-128 (packed) weight-only, dequant-on-the-fly linear | ✅ | `quant/quantize.py` |
| Perplexity (WikiText-2) + decode tok/s at batch 1 and 32 for BF16/INT8/INT4 | 🟡 `quant/eval.py` | |
| Paged-attention decode kernel replacing the gather | ⬜ the "more impressive second kernel"; it is also the main speed lever (see §5) | |
| Fused dequant-matmul (INT4) kernel, or torchao comparison labelled as such | ⬜ | |

### Step 5: API, benchmark harness, performance CI

| Item | Status | Where |
|---|---|---|
| OpenAI-compatible server: chat + completions, SSE streaming, `/v1/models`, `/metrics`, `/health`; engine loop in one background thread, an `asyncio.Queue` per request | ✅ the `openai` client streams from it (plain + speculative) | `server/` |
| Offline harness, online Poisson harness (1/2/4/8 req/s, TTFT/ITL p50/p95, goodput), naive HF server baseline | ✅ smoke-tested; 🟡 real curves | `bench/` |
| One JSON per run: config, hardware, versions, git commit, raw timings; plots only from JSON | ✅ | `bench/common.py`, `bench/plots.py` |
| CPU CI on every push (tests + lint) | ✅ | `.github/workflows/ci.yml` |
| GPU regression check vs `baseline.json`, fails at > 5%; deliberately slowed build fails | ✅ logic + test (`SPECDECODE_INJECT_SLEEP_MS`); 🟡 baseline on your GPU | `bench/check.py` |
| vLLM as an upper reference | 🟡 optional, Linux only | |

### Step 6: write-up

| Item | Status |
|---|---|
| README skeleton with correctness section, design notes, result tables waiting for numbers | ✅ |
| Headline plots, filled tables, "where it is slower than vLLM and why", demo GIF | 🟡 after the GPU runs |
| Resume bullets + interview questions | ✅ templates in `docs/INTERVIEW.md` (fill in numbers) |

**In one line:** all the code for Steps 1–5 is written, and every part that can be tested
without a GPU is tested (83 CPU tests). What's left is running it on a GPU, writing two
kernels, and the write-up.

---

## 2. Which machine does what

| Machine | Use it for |
|---|---|
| **Laptop without GPU** | Engine/scheduler/server work and the whole CPU test suite (`pytest`, ~1 min), reading results, the write-up. Everything runs on CPU with tiny random models; no downloads needed. |
| **RTX 4060 Laptop (8 GB)** | Development GPU *and*, if no desktop card turns up, the benchmark GPU. Target **Qwen3-1.7B** + draft **Qwen3-0.6B** in bf16 fit with ~2–3 GB left for KV. Draft training with LoRA. |
| **RTX 4090 (24 GB) / 5090 (32 GB)**, if you get one | Final benchmarks with a **Qwen3-4B** target. Re-run the whole `scripts/run_all_benchmarks.sh` there and name that GPU everywhere. |

Rules from the guide that matter here:

* **Final numbers come from one GPU type, named everywhere.** Don't mix 4060 and 4090 numbers in one
  table. If you get the 4090/5090 late, the 4060 results are still a complete project (a different
  crossover point, which is itself interesting: a laptop GPU is memory-bound sooner).
* Laptop GPUs throttle. Benchmark plugged in, in the "performance" power mode, with nothing else on
  the GPU; `collect_env()` records clocks/power/temperature into every JSON so you can spot throttled runs.

### Memory math (bf16; from the model configs, check `config.json`)

| | Weights | KV per token | Notes |
|---|---|---|---|
| Qwen3-0.6B (draft) | ~1.2 GB | 112 KiB (28 layers × 8 KV heads × 128 × 2 × 2 B) | |
| Qwen3-1.7B (target, 8 GB GPU) | ~3.4 GB | 112 KiB | target + draft = 224 KiB/token → ~2 GB holds ~9k tokens: batch 32 × ~300 tokens |
| Qwen3-4B (target, 24 GB GPU) | ~8 GB | 144 KiB (36 layers) | comfortable with the draft on a 4090/5090 |

On the 4060 at batch 32 with speculation, the KV pool can run out and cause preemptions. That's a
real result: report the preemption counter (it is in every JSON) rather than shrinking the benchmark
until the problem goes away.

### Software setup per machine

* **Windows laptops → use WSL2 (Ubuntu)**. Triton and vLLM are Linux-only; the NVIDIA Windows driver
  exposes the GPU to WSL2. Then `bash scripts/setup_env.sh`.
* RTX 40xx: any CUDA 12.x PyTorch wheel. **RTX 50xx (Blackwell, sm_120): needs a CUDA 12.8+ wheel**
  (`CUDA=cu128 bash scripts/setup_env.sh`) and a Triton recent enough for sm_120.
* CPU-only laptop: `CUDA=cpu bash scripts/setup_env.sh`.

---

## 3. GPU runbook (in order; each step's test stays green before the next)

```bash
git clone https://github.com/prabhav001/SpecDecode && cd SpecDecode
bash scripts/setup_env.sh && source .venv/bin/activate
bash scripts/download_models.sh            # add "4B" on a 24 GB card
pytest                                      # CPU suite, ~1 min
```

1. **Correctness on real weights.**
   `SPECDECODE_TARGET=models/Qwen3-1.7B SPECDECODE_DRAFT=models/Qwen3-0.6B pytest -m gpu -v`
   (fp32 strict token-exactness, bf16 exact-up-to-near-ties, Triton kernel in bf16, real distribution test).
2. **Fix the prompt set** before seeing any numbers:
   `python -m specdecode.bench.workloads build --out data/bench_prompts.jsonl --n 200 --seed 0`
3. **Step 1 numbers:** `bench.offline` (batch 1/8/32 vs HF) and `bench.prefix`.
4. **Step 2 numbers:** `bench.spec_sweep` (γ = 2, 4, 6, 8 × batch 1…64) and `bench.distribution`.
5. **Step 3:** build disjoint distillation prompts from the *train* split
   (`workloads build --dataset HuggingFaceH4/ultrachat_200k --split train_sft --n 20000 --seed 1 --exclude data/bench_prompts.jsonl --out data/distill_prompts.jsonl`),
   then `draft_training.generate_data` → `draft_training.train` (LoRA on 8 GB) → `draft_training.eval_acceptance`.
6. **Step 4:** `kernels.bench_rmsnorm`, `quant.eval`.
7. **Step 5:** servers + `bench.online` (see `scripts/run_all_benchmarks.sh`), then
   `bench.check --update-baseline` once, and `bench.check` before every performance PR.
8. `bench.plots` → `docs/img/`, fill the README tables.

`scripts/run_all_benchmarks.sh` runs steps 1–8 in one go.

---

## 4. Suggested timeline (part-time, adjust freely)

| Week | Work | Machine |
|---|---|---|
| 1 | Set up WSL2/CUDA on the 4060; GPU tests green; first offline + prefix numbers | 4060 |
| 2 | Profile a decode step; Triton paged-attention decode kernel; speculation sweep | 4060 |
| 3 | Distillation data (overnight) + LoRA training; drafts table | 4060 |
| 4 | Kernel + quant numbers; online benchmark vs HF (and vLLM); perf baseline | 4060 |
| 5 | If the 4090/5090 arrives: full re-run with the 4B target. Write-up, plots, demo GIF | 4090/5090 or 4060 |

---

## 5. Known gaps and the engineering still worth doing

Ranked by how much they will change the headline numbers:

1. **Attention read path.** The paged read gathers each sequence's K/V into a padded contiguous tensor
   every layer (correct, slow). At batch 32 this can cost more memory traffic than reading the weights.
   A Triton paged-attention *decode* kernel that reads blocks in place is the biggest single speed-up,
   and it's the guide's "more impressive second kernel". Keep the gather as the reference in tests.
2. **CPU overhead per step.** Python builds the metadata every step and there are no CUDA graphs. At
   batch 1 on a small model, launch overhead dominates. CUDA graphs for decode (fixed batch-size buckets)
   are the standard fix (nano-vllm does this).
3. **Speculative step cost.** The draft runs γ sequential passes, each with its own metadata build. Same
   two fixes apply.
4. **INT4 speed.** Dequantizing in PyTorch saves memory but not time. A fused dequant-matmul kernel (or a
   clearly labelled torchao comparison) is needed for a speed claim.
5. Chunked prefill, Medusa heads: stretch.

Expect vLLM to win clearly at large batch. The write-up should explain why (items 1–2 plus
FlashAttention/FlashInfer kernels), not claim parity.

---

## 6. Decisions still yours

* **Final benchmark GPU:** 4060 Laptop now; switch only if the 4090/5090 is available for the *whole*
  final pass.
* **Target size:** 1.7B on 8 GB; 4B on 24 GB+. Keep 0.6B as the draft either way (same tokenizer).
* **Benchmark temperature:** greedy (0) for throughput tables, 1.0 for the distribution test and
  distillation. Pick once and record it (it's in every JSON).

*Unverified facts carried over from the guide:* Qwen3 sizes and per-token KV math are from the model
configs as remembered, and GPU peak bandwidths are vendor figures. Training times are estimates.
Check them on your machine.
