"""Shared fixtures: tiny random-weight Qwen3 checkpoints written by Hugging Face.

The checkpoints are saved with ``save_pretrained`` (safetensors) and loaded by
*our* loader, so every test also exercises loading. HF stays the oracle.
"""

from __future__ import annotations

import os
import random

import pytest
import torch

VOCAB = 320


def tiny_config(seed_layers: int = 2, hidden: int = 64, **kw):
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=seed_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=kw.pop("head_dim", 16),
        max_position_embeddings=2048,
        rope_theta=10000.0,
        tie_word_embeddings=kw.pop("tie", True),
        initializer_range=kw.pop("init", 0.2),
        eos_token_id=None,
        **kw,
    )


def make_checkpoint(path: str, seed: int, **kw) -> str:
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(tiny_config(**kw)).eval()
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    model.save_pretrained(path, safe_serialization=True)
    return path


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory) -> str:
    return make_checkpoint(str(tmp_path_factory.mktemp("tiny_target")), seed=0)


@pytest.fixture(scope="session")
def tiny_untied_dir(tmp_path_factory) -> str:
    return make_checkpoint(str(tmp_path_factory.mktemp("tiny_untied")), seed=1, tie=False)


@pytest.fixture(scope="session")
def tiny_draft_dir(tmp_path_factory) -> str:
    """A different, smaller random model with the same vocabulary."""
    return make_checkpoint(str(tmp_path_factory.mktemp("tiny_draft")), seed=7, seed_layers=1, hidden=32)


@pytest.fixture(scope="session")
def tiny128_dir(tmp_path_factory) -> str:
    """Hidden/intermediate sizes divisible by 128, for INT4 group-128 quantization."""
    return make_checkpoint(
        str(tmp_path_factory.mktemp("tiny128")), seed=3, hidden=128, head_dim=32, init=0.05
    )


@pytest.fixture(scope="session")
def hf_model(tiny_dir):
    from transformers import Qwen3ForCausalLM

    return Qwen3ForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval()


@pytest.fixture(scope="session")
def our_model(tiny_dir):
    from specdecode.engine import load_model

    return load_model(tiny_dir, torch.float32, "cpu")


@pytest.fixture(scope="session")
def our_draft(tiny_draft_dir):
    from specdecode.engine import load_model

    return load_model(tiny_draft_dir, torch.float32, "cpu")


NUM_PROMPTS = int(os.environ.get("SPECDECODE_TEST_PROMPTS", "50"))
NEW_TOKENS = int(os.environ.get("SPECDECODE_TEST_NEW_TOKENS", "64"))


@pytest.fixture(scope="session")
def prompts() -> list[list[int]]:
    rng = random.Random(1234)
    return [[rng.randrange(VOCAB) for _ in range(rng.randint(3, 60))] for _ in range(NUM_PROMPTS)]


@pytest.fixture(scope="session")
def hf_greedy(hf_model, prompts) -> list[list[int]]:
    """HF generate, one prompt at a time (no padding effects): the oracle."""
    outs = []
    with torch.inference_mode():
        for p in prompts:
            ids = torch.tensor([p])
            g = hf_model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=NEW_TOKENS,
                min_new_tokens=NEW_TOKENS,
                do_sample=False,
            )
            outs.append(g[0, len(p) :].tolist())
    return outs
