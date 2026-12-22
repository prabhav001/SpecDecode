# Critical review of SpecDecode (December 2026)

A review of the code and plan from the point of view of someone who builds inference engines.
It led to the rewrite of [`PLAN.md`](PLAN.md). Where a claim was checked against the code, the
measurement is given. Items marked **fixed** are already in the repo.

**Overall:** the correctness work is the strongest part. Greedy output is token-for-token identical to
Hugging Face in every mode, and the distribution test also shows it catches a deliberately broken
sampler. The weaknesses are in **performance credibility and benchmark method**, which is what a project
about a speed question gets judged on.

---

## The six biggest problems

### 1. The crossover we'd measure would mostly reflect our engine's overhead
This is the main criticism *Speculative Decoding: Performance or Illusion?* (SpecDecode-Bench, MLSys
2026) makes of research prototypes. Today's engine fits it:

- no CUDA graphs: every one of roughly 400 kernel launches per pass goes through Python;
- batch metadata is rebuilt in Python on every pass: **0.6 ms per pass at batch 32, 1.65 ms at batch 128,
  9.8 ms for a 32 × 512-token prefill** (measured; host side only). A γ = 4 speculative step makes 5 passes;
- a GPU→CPU sync (`.tolist()`) after every draft pass prevents any overlap;
- attention gathers K/V into a padded copy on every layer.

For scale: on the RTX 4060 Laptop (256 GB/s), a Qwen3-1.7B decode step can't take less than about
**13 ms** (3.4 GB of weights ÷ 256 GB/s). If our step takes 30–40 ms, "the batch size where speculation
stops helping" describes Python overhead.

**Fix:** a roofline gate (report achieved bandwidth; no speculation claims until batch-1 decode is within
~1.5× of the floor). Make running vLLM with the same model pair on the same GPU **mandatory**, as the
control experiment.

### 2. The model pair is close to the worst case for draft-model speculation
Qwen3-0.6B and Qwen3-1.7B both have 28 layers. By bytes read, a draft pass costs about 0.35 of a target
pass. Without CUDA graphs both pay similar launch overhead, so the real cost ratio *c* is probably 0.5–0.7.
The speed-up formula (1 − α^(γ+1)) / ((1 − α)(γc + 1)) at α = 0.7, γ = 4, c = 0.6 gives **about 0.8×:
slower even at batch 1.** SpecDecode-Bench saw this pattern with Qwen3-8B and a 0.6B draft (poor despite
81% acceptance; c ≈ 37.5%), while a 1B draft for a 70B target (c ≈ 12.5%) was the best variant.

- The draft **doubles KV memory per token** (112 → 224 KiB), which halves how many sequences fit in 8 GB.
  The plan's comparisons ignored this.
- 26% of the 0.6B draft's bytes are its output layer (152k-token vocabulary); EAGLE-3 shrinks the draft
  vocabulary for this reason.

### 3. The benchmark method had built-in biases (**fixed**)
- **Fixed-length outputs (`ignore_eos`)**: past its natural end a model tends to repeat itself, which is
  easy to predict and inflates acceptance. → **Fixed:** requests stop at EOS by default and `--max-tokens` is
  only a cap. `--ignore-eos` is an explicit opt-in (still used by the regression gate, which compares the
  engine with itself). The Hugging Face baseline now counts tokens only up to EOS.
- **Random-token prompts were the default.** SPEED-Bench (NVIDIA, 2026) measured a ~23% overestimate of
  speculative throughput from random-token inputs. → **Fixed:** speculative benchmarks refuse synthetic
  prompts unless `--allow-synthetic` is passed, every result JSON records `workload`, and plots built from
  synthetic data say so.
- **Inter-token latency (ITL) was measured between emissions**, and one speculative step emits several
  tokens. With all drafts accepted: **mean ITL 4.7 ms vs a true time per output token of 0.97 ms, a 4.8×
  error**, and goodput was computed from it. → **Fixed:** ITL is now per token (an emission's gap is
  divided among the tokens it delivered); raw gaps are reported separately as `emission_gaps`. The online
  benchmark computes TPOT from the server's reported token count (it asks for `include_usage`, which vLLM
  needs) and bases goodput on TTFT + TPOT. The server's Prometheus metrics changed the same way.
- Hugging Face `generate` is a weak baseline; beating it tells a reviewer nothing. → vLLM becomes the
  required control (Phase 2 of the plan).

### 4. The scheduler isn't production-like
- **No chunked prefill.** Pending prefills always run first, so a long prompt stalls every running
  decode. Online p95 latency will look bad for reasons unrelated to speculation; vLLM has chunked prefill
  on by default.
- **No protection against preemption churn.** A preempted request is re-admitted immediately and
  preempted again. In the tiny-pool test: **18 preemptions, and 1,461 tokens prefilled for 545 prompt
  tokens (2.7× recompute)**. vLLM keeps a small free-block watermark to prevent this.
- **Speculation is all-or-nothing.** Production systems switch it off above a batch size or adapt γ
  (TurboSpec). That controller is the practical answer to our research question, and it wasn't in the plan.

### 5. A memory risk in the attention path (unverified)
Batched prefill pads every sequence to the longest and passes a boolean mask plus grouped-query attention
into PyTorch's SDPA. On CUDA that may fall back to the "math" implementation, which builds a
batch × heads × L × C score matrix and could run out of memory on 8 GB with batched long prompts.
**To check first on the GPU.** Fix: per-sequence or variable-length prefill (FlashAttention varlen /
FlashInfer) and a paged decode kernel.

### 6. The research question has already been answered at scale
SpecDecode-Bench (vLLM, H100), TurboSpec and Meta's Llama paper all show the speed-up shrinking as batch
size grows. Measuring "a crossover" again isn't a contribution. **Predicting** it from first principles
and checking the prediction is. Rough estimate, to be measured: the 4060 becomes compute-bound at around
40–80 tokens per forward pass, and a γ = 4 step gives the target 5 tokens per sequence, so the crossover
should be near batch 8–16. An H100's balance point is about 5× higher, consistent with the paper still
seeing gains at batch 128.

---

## What was left out but shouldn't have been
- The draft/target cost ratio *c*, a per-step time breakdown (draft / verify / sampling / overhead), and
  profiler traces (`nsys`, torch.profiler).
- Bandwidth utilisation of the engine itself.
- **Context length** as a second axis (MagicDec: speculation helps again at large batch when the KV cache
  dominates memory traffic).
- Comparisons **at equal memory** (the draft's KV costs batch capacity).
- Cheap drafters: an **n-gram / prompt-lookup** baseline and an **EAGLE-style chain head**. The guide's
  reason for deferring Route B ("needs tree attention") doesn't apply to chain EAGLE, which is what the
  paper and production systems run.
- A training loss aligned with acceptance (acceptance = 1 − TVD(p, q); DistillSpec), and training at the
  temperature we benchmark.
- Real, categorised workloads (ShareGPT, InstructCoder, GSM8K, CNN/DM; SPEED-Bench's diverse split).
- Acceptance **by token position and by request**, not just an average α (the formula assumes every token
  is accepted independently with the same probability).
- Robustness tests: a randomised stress test of the block manager, server aborts and disconnects,
  long-context runs.
- A protocol for laptop run-to-run variance: interleave the configurations being compared, flag thermally
  throttled runs from the recorded clocks, report spread.

## What to cut or re-aim
- **INT8/INT4 with dequantisation in PyTorch** only yields a perplexity table; speed gets worse. Drop it,
  or re-aim it (a quantised target would let Qwen3-4B fit in 8 GB; a quantised copy of the target could be
  its own draft).
- **The fused RMSNorm kernel** has a tiny end-to-end effect. Keep it as done; the kernel that matters is
  paged decode attention.
- The self-hosted GPU CI job is overkill; running `bench.check` by hand is enough.

## Smaller code issues noted
- `logits_to_probs` sorts the full vocabulary for top-k/top-p on every verify row (B·(γ+1) × 152k).
- The draft prefill runs after the target prefill, in sequence.
- KV sizing reserves a fixed 1 GB of headroom instead of measuring peak activation and logits memory.
- `max_num_batched_tokens` limits prefill only.
- `hf_server.py` (naive HF baseline) has no automated test (it needs a real tokenizer).

## Sources
- Liu, Yu, Park, Stoica, Cheung. *Speculative Decoding: Performance or Illusion?* MLSys 2026.
  [arXiv 2601.11580](https://arxiv.org/abs/2601.11580) · project page specdecode-bench.github.io ·
  [code](https://github.com/SpecDecode-Bench/vllm)
- Abramovich et al. (NVIDIA). *SPEED-Bench.* [arXiv 2604.09557](https://arxiv.org/abs/2604.09557)
- Liu et al. *TurboSpec* (formerly SmartSpec). [arXiv 2406.14066](https://arxiv.org/abs/2406.14066)
- *MagicDec.* [arXiv 2408.11049](https://arxiv.org/abs/2408.11049)
- Li et al. *EAGLE-3.* [arXiv 2503.01840](https://arxiv.org/abs/2503.01840)
- *Efficient Speculative Decoding for Llama at Scale* (Meta). [arXiv 2508.08192](https://arxiv.org/abs/2508.08192)
- *SuffixDecoding.* [arXiv 2411.04975](https://arxiv.org/abs/2411.04975)
- Zhou et al. *DistillSpec* (2023): divergence choice and on-policy data for draft distillation.
