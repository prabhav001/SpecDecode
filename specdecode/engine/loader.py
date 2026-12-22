"""safetensors -> our modules. Hugging Face is never used to build the model.

Parameter names in ``model.py`` match HF checkpoint names, so loading is a
direct copy. Weights are materialised straight onto the target device in the
target dtype (the model is built on the meta device first), so a 4B model never
needs an fp32 copy in memory.
"""

from __future__ import annotations

import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .config import ModelConfig
from .model import TransformerLM


def _weight_files(path: str) -> list[str]:
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
        return [os.path.join(path, n) for n in names]
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    return files


def load_model(
    path: str, dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cuda"
) -> TransformerLM:
    cfg = ModelConfig.from_pretrained(path)
    with torch.device("meta"):
        model = TransformerLM(cfg)

    state: dict[str, torch.Tensor] = {}
    dev = str(device)
    for file in _weight_files(path):
        with safe_open(file, framework="pt", device=dev) as f:
            for name in f.keys():
                state[name] = f.get_tensor(name).to(dtype)

    if cfg.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    allowed_missing = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
    model.tie_weights()
    return model.eval()


def save_model(model: TransformerLM, out_dir: str, src_dir: str | None = None) -> None:
    """Save as an HF-compatible checkpoint (config + tokenizer copied from ``src_dir``)."""
    os.makedirs(out_dir, exist_ok=True)
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    if model.cfg.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    save_file(state, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    if src_dir is not None:
        for name in os.listdir(src_dir):
            if name.endswith(".safetensors") or name == "model.safetensors.index.json":
                continue
            src = os.path.join(src_dir, name)
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(out_dir, name))
