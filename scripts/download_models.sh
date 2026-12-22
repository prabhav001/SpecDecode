#!/usr/bin/env bash
# Download the Qwen3 pair into ./models (needs: pip install -U "huggingface_hub[cli]").
#   bash scripts/download_models.sh            # 0.6B draft + 1.7B target (fits an 8 GB GPU)
#   bash scripts/download_models.sh 4B         # also the 4B target (needs >= 16 GB, 24 GB comfortable)
set -euo pipefail
mkdir -p models
models=("Qwen/Qwen3-0.6B" "Qwen/Qwen3-1.7B")
if [[ "${1:-}" == "4B" ]]; then models+=("Qwen/Qwen3-4B"); fi
for m in "${models[@]}"; do
  name="${m#*/}"
  echo "==> $m -> models/$name"
  huggingface-cli download "$m" --local-dir "models/$name" \
    --include "*.safetensors" "*.json" "*.txt" "tokenizer*" "merges.txt" "vocab.json"
done
