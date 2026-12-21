# Resume bullets and interview preparation

## Resume bullets (fill in your numbers from `bench_results/*.json`)

* **Inference / ML systems roles:** Built an LLM inference engine in PyTorch with continuous batching,
  paged KV cache and prefix caching; **[x] tokens/s at batch 32 on [GPU], [y]× Hugging Face generate**.
* **LLM research / efficiency roles:** Implemented distribution-preserving speculative decoding and
  distilled a **[0.6B]** draft that raised acceptance rate from **[a] to [b]**, cutting latency **[c]×**
  at batch 1; measured the crossover where speculation stops paying off at batch **[n]**.
* **GPU / performance roles:** Wrote a fused Triton RMSNorm kernel reaching **[z]% of peak memory
  bandwidth ([w]× PyTorch)**; INT4 weight-only quantization with **[p]% perplexity increase**.

## Questions to rehearse

| Question | What a strong answer covers | Where in this repo |
|---|---|---|
| Why is decoding memory-bound? | Each step reads all weights and the KV cache for one token per sequence; little arithmetic per byte | `bench/offline.py` numbers at batch 1 vs 32 |
| What problem does paged KV solve? | Fragmentation and over-reservation; sharing blocks across sequences | `engine/kv_cache.py` |
| How does prefix caching decide two blocks are the same? | Chain hash of the block's tokens and everything before it (plus a token check against collisions) | `chain_hash`, `BlockManager.allocate` |
| Prove rejection sampling keeps the target distribution | Accept with min(1, p/q), resample from the normalised max(0, p − q); sum the two cases to get p | docstring of `engine/speculative.py`; the chi-square test and its deliberate failure |
| Why does speculation help less at large batch? | Target passes stop being memory-bound; the draft's work is no longer free | `bench/spec_sweep.py` crossover plot |
| What limits acceptance rate? | Draft–target mismatch, temperature, text type | α per category from `eval_acceptance.py` |
| What did your kernel save and how did you measure it? | Bytes moved, bandwidth achieved, do_bench, warm-up and synchronisation | `kernels/bench_rmsnorm.py` |
| Weight-only vs weight-and-activation quantization? | Weight-only helps memory-bound decode; activation quantization needs calibration and helps compute-bound prefill | `quant/` |
| How does rollback work after a rejection? | Both caches keep only committed positions; blocks past the new length are released; hashes are registered only for committed, computed blocks so a rejected token can never enter the prefix cache | `_postprocess` in `engine/llm.py`, `BlockManager.truncate/register` |
| Why does the draft sometimes feed two tokens? | After a fully accepted step the draft never saw its own last proposal; it catches up with a 2-token mini-prefill | `SpeculativeDecoder.step` |
