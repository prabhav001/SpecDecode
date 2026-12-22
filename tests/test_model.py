"""Step 1.1: our transformer vs Hugging Face — logits and greedy tokens."""

import pytest
import torch

from specdecode.engine import load_model
from specdecode.engine.reference import generate_contiguous, generate_no_cache


def test_logits_match_hf_fp32(hf_model, our_model):
    x = torch.randint(0, 320, (3, 40), generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        ref, ours = hf_model(x).logits, our_model(x)
    torch.testing.assert_close(ours, ref, atol=1e-4, rtol=1e-4)


def test_untied_lm_head(tiny_untied_dir):
    from transformers import Qwen3ForCausalLM

    hf = Qwen3ForCausalLM.from_pretrained(tiny_untied_dir, dtype=torch.float32).eval()
    ours = load_model(tiny_untied_dir, torch.float32, "cpu")
    assert ours.lm_head.weight.data_ptr() != ours.model.embed_tokens.weight.data_ptr()
    x = torch.randint(0, 320, (1, 25))
    with torch.inference_mode():
        torch.testing.assert_close(ours(x), hf(x).logits, atol=1e-4, rtol=1e-4)


def test_logits_match_hf_bf16(tiny_dir):
    """The guide's bar: max |diff| under ~1e-2 in bf16."""
    from transformers import Qwen3ForCausalLM

    hf = Qwen3ForCausalLM.from_pretrained(tiny_dir, dtype=torch.bfloat16).eval()
    ours = load_model(tiny_dir, torch.bfloat16, "cpu")
    x = torch.randint(0, 320, (2, 32), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        diff = (ours(x).float() - hf(x).logits.float()).abs().max().item()
    assert diff < 1e-2, diff


def test_no_cache_loop_token_exact(our_model, prompts, hf_greedy):
    n = min(10, len(prompts))  # the no-cache loop is O(T^2); a subset is enough
    for p, ref in zip(prompts[:n], hf_greedy[:n]):
        assert generate_no_cache(our_model, p, len(ref)) == ref


def test_contiguous_cache_token_exact(our_model, prompts, hf_greedy):
    """The guide's first test: 50 prompts x 64 greedy tokens, identical to HF generate."""
    for i, (p, ref) in enumerate(zip(prompts, hf_greedy)):
        assert generate_contiguous(our_model, p, len(ref)) == ref, f"prompt {i}"


@pytest.mark.parametrize("bad_key", ["model.norm.weight"])
def test_loader_rejects_missing_weights(tiny_dir, tmp_path, bad_key):
    import shutil

    from safetensors.torch import load_file, save_file

    for f in ["config.json", "generation_config.json"]:
        shutil.copy(f"{tiny_dir}/{f}", tmp_path / f)
    sd = load_file(f"{tiny_dir}/model.safetensors")
    sd.pop(bad_key)
    save_file(sd, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="missing"):
        load_model(str(tmp_path), torch.float32, "cpu")
