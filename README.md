# SpecDecode

An LLM inference engine written from scratch in PyTorch: **continuous batching, a paged KV cache,
prefix caching and speculative decoding with a draft model you train yourself**, behind an
OpenAI-compatible streaming API. The question it is built to answer:

> **Can a roofline model predict the batch size and context length at which speculative decoding stops
> paying off on a given GPU, and how far do a cheap trained draft and an adaptive controller move that
> boundary?**

> **Status:** all six steps of the build guide are implemented, and the parts that don't need a GPU
> are tested (91 CPU tests, with Hugging Face as the reference). A [critical review](docs/REVIEW.md)
> found that the engine's overhead would dominate any speed-up measured today, so no speculation numbers
> are published until the engine passes a roofline gate. [`docs/PLAN.md`](docs/PLAN.md) has the
> revised plan, what's left, and which machine does what.

<!-- Headline plots go here once bench_results/ has real runs:
![throughput](docs/img/throughput_vs_batch.png) ![speculation](docs/img/spec_speedup_vs_batch.png) -->

**GPU:** _not yet benchmarked_. Main GPU: RTX 4090 (24 GB), Qwen3-4B target + Qwen3-0.6B draft. Second GPU
for checking the prediction: RTX 4060 Laptop (8 GB), Qwen3-1.7B. Picking the project up on a new machine:
[`docs/HANDOFF.md`](docs/HANDOFF.md).

---

## Quick start

```bash
# Linux or WSL2. CPU-only machines: CUDA=cpu. RTX 50xx: CUDA=cu128 (or newer).
bash scripts/setup_env.sh && source .venv/bin/activate
pytest                                   # CPU suite, about a minute, no downloads
bash scripts/download_models.sh          # Qwen3-0.6B + Qwen3-1.7B into ./models
```

```python
from specdecode import LLM, SamplingParams

llm = LLM("models/Qwen3-1.7B", draft="models/Qwen3-0.6B", num_speculative_tokens=4)
out = llm.generate(
    ["Explain paged attention in two sentences."], SamplingParams(temperature=0, max_tokens=128)
)
print(out[0].text, llm.stats()["speculative"])
```

```bash
python -m specdecode.server --model models/Qwen3-1.7B --draft models/Qwen3-0.6B --port 8000
```

```python
from openai import OpenAI  # any OpenAI client works unchanged

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
for chunk in client.chat.completions.create(
    model="Qwen3-1.7B", stream=True, messages=[{"role": "user", "content": "Hello!"}]
):
    print(chunk.choices[0].delta.content or "", end="")
```

---

## Architecture

```
            ┌──────────── engine loop (one background thread) ─────────────┐
 HTTP ──►   │  Scheduler: waiting → running → finished, preempt newest     │
 asyncio    │      │ prefill batch          │ decode batch                 │
 queues ◄── │      ▼                        ▼                              │
            │  ModelRunner (packed tokens, slot mapping, block tables)     │
            │      │                 draft proposes γ tokens (γ passes)    │
            │      │                 target scores all γ+1 in ONE pass     │
            │      ▼                 verify: accept run + 1 token          │
            │  BlockManager (shared by draft & target): alloc, prefix hash,│
            │  ref counts, LRU eviction, rollback of rejected tokens       │
            └──────────────────────────────────────────────────────────────┘
```

```
specdecode/
├── engine/
│   ├── model.py          # Qwen3-style transformer: RoPE, RMSNorm, SwiGLU, GQA, q/k-norm
│   ├── loader.py         # safetensors -> our modules (HF never builds the model)
│   ├── attention.py      # dense / contiguous-KV / paged attention backends
│   ├── kv_cache.py       # block allocator, block tables, prefix hashing, KV tensor pool
│   ├── scheduler.py      # continuous batching: waiting, running, preempted
│   ├── runner.py         # packs a batch into one forward pass (slot mapping, masks)
│   ├── sampler.py        # greedy, temperature, top-k, top-p
│   ├── speculative.py    # draft proposal, verification, rejection sampling, stats
│   ├── reference.py      # no-cache and contiguous-cache reference loops
│   └── llm.py            # engine entry point: LLM.generate / add_request / step
├── kernels/              # Triton fused add+RMSNorm + benchmark
├── quant/                # INT8 / INT4 weight-only linear layers, perplexity + speed eval
├── draft_training/       # distillation data (our engine), top-k KL loss, LoRA, trainer, α eval
├── server/               # OpenAI-compatible API, Prometheus metrics
└── bench/                # workloads, offline/online/spec-sweep/prefix harnesses, regression check, plots
tests/                    # token-exact tests vs Hugging Face, distribution tests, everything else
```

---

## Correctness

These tests run on every push, on CPU, against tiny random-weight Qwen3 checkpoints that Hugging Face
writes and our loader reads. `pytest -m gpu` repeats them on the real models.

* **Token-exact with Hugging Face under greedy decoding.** 50 prompts × 64 tokens give token IDs
  identical to `transformers.generate`. That holds for the no-cache loop, the contiguous cache,
  batched paged decoding (block sizes 1/4/16), random arrival times, preemption under a tiny KV pool,
  prefix-cache hits, and greedy speculative decoding with γ = 1, 2, 4, 7. Logits match HF exactly in
  fp32 and within 1e-2 in bf16.
* **Rollback.** A test hook corrupts the draft's token at position j = 0…3 to force a rejection
  exactly there. Output stays exact, and every KV block returns to the pool at the end.
* **Speculative sampling leaves the distribution unchanged.** The test draws 20,000 plain and 20,000
  speculative samples at temperature 1.0. It bins tokens 2–3 by pair (top 50 pairs plus "other") and
  runs a chi-square test of homogeneity. The correct algorithm gives p > 0.01. **With the residual step
  deliberately removed, the same test gives p < 1e-6**, so the test catches the bug. The verification
  rule is also tested on its own against synthetic probability distributions (200,000 draws).
* **Draft distillation works end to end.** In miniature: engine-generated soft labels train a
  distilled draft, and α rises on held-out prompts (0.34 → 0.43 on the toy pair).
* Every benchmark JSON records the GPU, driver, CUDA, PyTorch, Triton and transformers versions, git
  commit, prompt set and seed.

---

## Design notes

* **Block size 16.** Small enough that a sequence wastes at most 15 slots. Large enough that block
  tables and prefix hashing stay cheap. Tests also run with 1 and 4.
* **One block manager for draft and target.** Both models use the same block IDs, in separate tensor
  pools. Admission, preemption and rollback are each decided once, and a prefix-cache hit is valid for
  both models.
* **Prefix hashing.** `hash(parent_hash, block_tokens)`, so a block's identity includes its whole
  prefix. The stored tokens are compared too, so a hash collision can't silently share a block. A
  block is registered only when its K/V has been computed for *committed* tokens in both caches, which
  means a rejected speculative token can never enter the cache. A fully cached prompt still recomputes
  its last block, because its logits are needed.
* **Scheduler.** Prefill-first, FCFS admission within a token budget. Decode runs every running
  sequence. When blocks run out, the newest sequence is preempted, freed, and later recomputed (prefix
  caching makes the recompute cheaper). Every preemption is logged and counted.
* **Speculative bookkeeping.** The target cache always holds every token except the newest. After a
  fully accepted step, the draft trails by one token and catches up with a 2-token mini-prefill. After
  a rejection, both caches are cut back to the committed length and empty blocks are released. Greedy
  verification uses argmax equality. Sampling uses batched rejection sampling, and temperature and
  top-p are applied identically to p and q.
* **Attention read path.** The reference implementation gathers K/V through the block table into a
  padded tensor and calls SDPA (with GQA head sharing). It's correct and simple; replacing it with a
  Triton paged-attention kernel is the next big speed-up (see the plan).

---

## Benchmark rules

Fixed before any numbers were seen. Each one closes a known way speculative-decoding benchmarks mislead:

* **Real prompts.** Speculative benchmarks refuse random-token prompts unless `--allow-synthetic` is
  given: random inputs skew acceptance (SPEED-Bench measured a ~23% throughput overestimate). Every
  result JSON records its `workload`, and plots built from synthetic prompts say so.
* **Natural stopping.** Requests stop at EOS; `--max-tokens` is only a cap. Forcing extra tokens makes the
  model repeat itself, which inflates acceptance. Engines are compared by token throughput.
* **Per-token latency.** A speculative step emits several tokens at once, so the gap between emissions
  isn't an inter-token latency. ITL divides each gap among the tokens delivered, TPOT uses the server's
  token count, and raw `emission_gaps` are reported separately.
* Warm-up before timing, `torch.cuda.synchronize()` around timed regions, p50/p95 over ≥ 5 runs, and one
  JSON per run with hardware, versions, git commit and raw timings. Plots come only from those files.

---

## Results (to be filled from `bench_results/*.json`; plots from `python -m specdecode.bench.plots`)

| Metric | What it shows | Result |
|---|---|---|
| Throughput (tok/s) at batch 1, 8, 32 vs HF generate | the engine is real | _pending_ |
| TTFT, time per output token (TPOT), per-token ITL, p50/p95 | user-facing latency | _pending_ |
| Achieved bandwidth at batch 1 vs the weight-read floor | the engine is fast enough for speculation results to mean anything | _pending_ |
| Accepted tokens per verification step: off-the-shelf vs distilled draft | value of training the draft | _pending_ |
| Speculative speed-up at batch 1 vs batch 32, crossover batch | where speculation stops helping | _pending_ |
| Perplexity and speed for BF16 / INT8 / INT4 | the compression trade-off | _pending_ |
| Triton fused add+RMSNorm vs PyTorch (and % of peak bandwidth) | kernel skills, measured | _pending_ |

**Drafts** (γ = 4)

| Draft | α (held-out) | Tokens per target pass | Speed-up batch 1 | Speed-up batch 32 |
|---|---|---|---|---|
| Off-the-shelf Qwen3-0.6B | | | | |
| Distilled Qwen3-0.6B | | | | |

### Where it is slower than vLLM, and why

_To be written from measurements._ The expected causes are the gather-based attention read, per-step
Python metadata building, and no CUDA graphs. Phase 1 of `docs/PLAN.md` addresses them.

---

## Reproduce

```bash
TARGET=models/Qwen3-1.7B DRAFT=models/Qwen3-0.6B bash scripts/run_all_benchmarks.sh
python -m specdecode.bench.check --model models/Qwen3-1.7B   # perf regression gate (>5% fails)
```

Individual commands are documented at the top of each script in `specdecode/bench/`,
`specdecode/draft_training/`, `specdecode/quant/` and `specdecode/kernels/`.

## References

* Leviathan et al., 2023, *Fast Inference from Transformers via Speculative Decoding*;
  Chen et al., 2023, *Accelerating Large Language Model Decoding with Speculative Sampling*
* Kwon et al., 2023, *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM)
* nano-vllm: a compact reference engine (prefix caching, paged KV, CUDA graphs)
* EAGLE, Medusa: trained draft heads for speculative decoding
* Triton: kernel language and `triton.testing.do_bench`
* Liu et al., 2026, *Speculative Decoding: Performance or Illusion?* (SpecDecode-Bench, MLSys 2026),
  [arXiv 2601.11580](https://arxiv.org/abs/2601.11580): speculation in vLLM across variants and batch sizes
* *SPEED-Bench* (NVIDIA, 2026), [arXiv 2604.09557](https://arxiv.org/abs/2604.09557): diverse workloads;
  why random-token benchmarks mislead
* *TurboSpec* (formerly SmartSpec), [arXiv 2406.14066](https://arxiv.org/abs/2406.14066): goodput-driven
  adaptive speculation length
* *MagicDec*, [arXiv 2408.11049](https://arxiv.org/abs/2408.11049): speculation at large batch with long contexts
* See [`docs/REVIEW.md`](docs/REVIEW.md) for the full list and how each one shaped the plan
