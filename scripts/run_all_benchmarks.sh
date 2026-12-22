#!/usr/bin/env bash
# The full GPU benchmark pass, in order. Every command writes JSON into bench_results/.
#   TARGET=models/Qwen3-1.7B DRAFT=models/Qwen3-0.6B bash scripts/run_all_benchmarks.sh
# Until Phase 1 of docs/PLAN.md passes its roofline gate, treat the speculation numbers from this
# script as pre-optimisation baselines, not results (see docs/REVIEW.md, problem 1).
set -euo pipefail
TARGET="${TARGET:-models/Qwen3-1.7B}"
DRAFT="${DRAFT:-models/Qwen3-0.6B}"
DISTILLED="${DISTILLED:-checkpoints/qwen3-0.6b-distilled}"
PROMPTS="${PROMPTS:-data/bench_prompts.jsonl}"

[[ -f "$PROMPTS" ]] || python -m specdecode.bench.workloads build --out "$PROMPTS" --n 200 --seed 0

# correctness first
SPECDECODE_TARGET="$TARGET" SPECDECODE_DRAFT="$DRAFT" pytest -m gpu -q

# Step 1: throughput vs batch size against HF, prefix caching
python -m specdecode.bench.offline --model "$TARGET" --prompts "$PROMPTS" --batch-sizes 1 8 32 --engines specdecode hf
python -m specdecode.bench.prefix --model "$TARGET" --prefix-len 1000 --n 32

# Step 2: speculation sweep (off-the-shelf draft) + distribution test on real models
python -m specdecode.bench.spec_sweep --model "$TARGET" --draft "$DRAFT" --prompts "$PROMPTS" \
  --gammas 2 4 6 8 --batch-sizes 1 2 4 8 16 32 64 --runs 3
python -m specdecode.bench.distribution --model "$TARGET" --draft "$DRAFT" --n 20000

# Step 3: drafts table (needs the distilled checkpoint, see docs/PLAN.md Step 3)
if [[ -d "$DISTILLED" ]]; then
  python -m specdecode.draft_training.eval_acceptance --target "$TARGET" --drafts "$DRAFT" "$DISTILLED" \
    --prompts "$PROMPTS"
fi

# Step 4: kernel + quantization
python -m specdecode.kernels.bench_rmsnorm --hidden "$(python -c "import json;print(json.load(open('$TARGET/config.json'))['hidden_size'])")" \
  --out bench_results/kernel_rmsnorm.json
python -m specdecode.quant.eval --model "$TARGET" --schemes bf16 int8 int4 --max-windows 40

# Step 5: online (Poisson arrivals over HTTP): our server, then the naive HF server
serve_and_bench() {  # $1 label, $2 port, rest: server command
  local label="$1" port="$2"; shift 2
  "$@" & local pid=$!
  until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; do sleep 2; done
  python -m specdecode.bench.online --base-url "http://127.0.0.1:$port" --label "$label" \
    --prompts "$PROMPTS" --tokenizer "$TARGET" --rates 1 2 4 8 --num-requests 100
  kill "$pid"; wait "$pid" 2>/dev/null || true
}
serve_and_bench specdecode 8000 python -m specdecode.server --model "$TARGET" --port 8000
serve_and_bench specdecode-spec 8000 python -m specdecode.server --model "$TARGET" --draft "$DRAFT" --port 8000
serve_and_bench hf 8001 python -m specdecode.bench.hf_server --model "$TARGET" --port 8001
# optional upper reference, if vLLM is installed:
#   serve_and_bench vllm 8002 vllm serve "$TARGET" --port 8002

# plots from JSON
python -m specdecode.bench.plots --results bench_results --out docs/img
