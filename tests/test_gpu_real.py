"""The guide's Step 1/2 tests on the REAL models. Run on the GPU machine:

    SPECDECODE_TARGET=models/Qwen3-1.7B SPECDECODE_DRAFT=models/Qwen3-0.6B pytest -m gpu -v

* fp32: strict token-exactness vs HF generate (50 prompts x 64 greedy tokens).
* bf16: different (equally valid) kernel orderings can flip a near-tie, so a
  divergence is accepted only where HF's own top-2 logit gap is tiny; anything
  else is a real bug.
"""

import os

import pytest
import torch

from specdecode.engine import LLM, SamplingParams, load_model
from specdecode.engine.reference import generate_contiguous

TARGET = os.environ.get("SPECDECODE_TARGET", "models/Qwen3-0.6B")
DRAFT = os.environ.get("SPECDECODE_DRAFT", "models/Qwen3-0.6B")
N_PROMPTS, N_TOKENS = 50, 64

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(
        not os.path.isdir(TARGET), reason=f"{TARGET} not downloaded (scripts/download_models.sh)"
    ),
]

TEXTS = [
    "Explain how a hash map works.",
    "Write a Python function that reverses a linked list.",
    "What is the derivative of x^3 * sin(x)?",
    "Summarise the causes of the French Revolution.",
    "Give me three tips for a job interview.",
    "Translate 'good morning, how are you?' into Spanish and French.",
    "Why is the sky blue?",
    "Write a haiku about GPUs.",
    "What is the difference between TCP and UDP?",
    "Solve: 3x + 7 = 22.",
]


def _prompts(tok):
    out = []
    for i in range(N_PROMPTS):
        msgs = [{"role": "user", "content": f"{TEXTS[i % len(TEXTS)]} (variant {i})"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        out.append(list(ids["input_ids"] if isinstance(ids, dict) else ids))
    return out


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TARGET)


def _hf_greedy(dtype, prompts):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(TARGET, dtype=dtype).cuda().eval()
    outs = []
    with torch.inference_mode():
        for p in prompts:
            x = torch.tensor([p], device="cuda")
            g = hf.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=N_TOKENS,
                min_new_tokens=N_TOKENS,
                do_sample=False,
            )
            outs.append(g[0, len(p) :].tolist())
    return hf, outs


def _near_tie(hf, prompt, ref, i, gap=0.1) -> bool:
    with torch.inference_mode():
        logits = hf(torch.tensor([prompt + ref[:i]], device="cuda")).logits[0, -1].float()
    top2 = logits.topk(2).values
    return (top2[0] - top2[1]).item() < gap


def test_fp32_token_exact(tok):
    prompts = _prompts(tok)
    hf, ref = _hf_greedy(torch.float32, prompts)
    del hf
    torch.cuda.empty_cache()
    model = load_model(TARGET, torch.float32, "cuda")
    for p, r in zip(prompts[:10], ref[:10]):
        assert generate_contiguous(model, p, N_TOKENS) == r
    llm = LLM(model, dtype="fp32")
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=N_TOKENS, ignore_eos=True))
    for i, (o, r) in enumerate(zip(outs, ref)):
        assert o.token_ids == r, f"prompt {i}"


@pytest.mark.parametrize("draft", [None, "draft"])
def test_bf16_token_exact_up_to_near_ties(tok, draft):
    prompts = _prompts(tok)
    hf, ref = _hf_greedy(torch.bfloat16, prompts)
    llm = LLM(TARGET, DRAFT if draft else None, dtype="bf16", num_speculative_tokens=4)
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=N_TOKENS, ignore_eos=True))
    exact = 0
    for p, o, r in zip(prompts, outs, ref):
        if o.token_ids == r:
            exact += 1
            continue
        i = next(j for j, (a, b) in enumerate(zip(o.token_ids, r)) if a != b)
        assert _near_tie(hf, p, r, i), f"divergence at token {i} is not a near-tie: a real bug"
    print(f"bf16 exact: {exact}/{len(prompts)} (the rest diverge at near-ties)")
    if llm.spec:
        print(llm.spec.stats())


def test_distribution_real_models():
    import json

    from specdecode.bench.distribution import main

    path = main(
        ["--model", TARGET, "--draft", DRAFT, "--n", "20000", "--out", "bench_results/distribution.json"]
    )
    d = json.load(open(path))
    assert d["correct"]["p_value"] > 0.01
    assert d["broken_no_residual"]["p_value"] < 0.01
