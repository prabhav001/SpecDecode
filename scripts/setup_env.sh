#!/usr/bin/env bash
# One-time setup on Linux / WSL2 (Ubuntu). Pick the CUDA build that matches your GPU:
#   RTX 40xx (Ada, sm_89): any recent CUDA 12.x wheel
#   RTX 50xx (Blackwell, sm_120): needs a CUDA 12.8+ wheel (torch >= 2.7, cu128 or newer)
# CPU-only laptop: CUDA="cpu"
set -euo pipefail
CUDA="${CUDA:-cu128}"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA}"
pip install -e ".[dev,bench]"
pip install -U "huggingface_hub[cli]"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PY
