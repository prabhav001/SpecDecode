"""Model configuration, read straight from a Hugging Face ``config.json``.

Supports the Qwen2 / Qwen3 decoder families (one family is enough for this
project: draft and target must share a tokenizer).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = False
    model_type: str = "qwen3"
    qk_norm: bool = True  # Qwen3: per-head RMSNorm on q and k
    qkv_bias: bool = False  # Qwen2: bias on q, k, v projections
    o_bias: bool = False
    eos_token_ids: list[int] = field(default_factory=list)
    bos_token_id: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        model_type = d.get("model_type", "qwen3")
        if model_type not in ("qwen3", "qwen2"):
            raise NotImplementedError(f"model_type {model_type!r} is not supported (qwen2/qwen3 only)")

        rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type not in ("default", None):
            raise NotImplementedError(f"rope type {rope_type!r} is not supported")
        rope_theta = rope.get("rope_theta", d.get("rope_theta", 1_000_000.0))

        heads = d["num_attention_heads"]
        head_dim = d.get("head_dim") or d["hidden_size"] // heads

        if model_type == "qwen3":
            bias = bool(d.get("attention_bias", False))
            qk_norm, qkv_bias, o_bias = True, bias, bias
        else:  # qwen2
            qk_norm, qkv_bias, o_bias = False, True, False

        eos = d.get("eos_token_id")
        eos_ids = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))

        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=heads,
            num_key_value_heads=d.get("num_key_value_heads", heads),
            head_dim=head_dim,
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            max_position_embeddings=d.get("max_position_embeddings", 40960),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            model_type=model_type,
            qk_norm=qk_norm,
            qkv_bias=qkv_bias,
            o_bias=o_bias,
            eos_token_ids=eos_ids,
            bos_token_id=d.get("bos_token_id"),
        )

    @classmethod
    def from_pretrained(cls, path: str) -> ModelConfig:
        with open(os.path.join(path, "config.json")) as f:
            cfg = cls.from_dict(json.load(f))
        # generation_config.json often carries the full EOS list (e.g. <|im_end|> and <|endoftext|>).
        gen_path = os.path.join(path, "generation_config.json")
        if os.path.exists(gen_path):
            with open(gen_path) as f:
                eos = json.load(f).get("eos_token_id")
            if eos is not None:
                ids = [eos] if isinstance(eos, int) else list(eos)
                cfg.eos_token_ids = sorted(set(cfg.eos_token_ids) | set(ids))
        return cfg

    def kv_bytes_per_token(self, dtype_bytes: int) -> int:
        """K and V, every layer, one token."""
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * dtype_bytes
