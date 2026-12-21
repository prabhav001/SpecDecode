"""Step 3 in miniature: engine-generated soft labels -> distilled draft -> higher alpha."""

import os
import random

import torch

from specdecode.draft_training.data import collate
from specdecode.draft_training.generate_data import generate
from specdecode.draft_training.lora import apply_lora, merge_lora
from specdecode.draft_training.loss import topk_kl
from specdecode.draft_training.train import build_parser, train
from specdecode.engine import LLM, SamplingParams, load_model


def test_topk_kl_zero_when_equal():
    logits = torch.randn(6, 50)
    lp = torch.log_softmax(logits, -1)
    vals, ids = lp.topk(50, -1)
    assert topk_kl(logits, ids, vals, ce_weight=0.0).abs() < 1e-6
    assert topk_kl(torch.randn(6, 50), ids, vals, ce_weight=0.0) > 0


def test_lora_starts_as_identity_and_merges():
    lin = torch.nn.Linear(16, 8)
    model = torch.nn.Sequential()
    model.add_module("q_proj", lin)
    x = torch.randn(3, 16)
    ref = lin(x).detach()
    params = apply_lora(model, r=4, alpha=8)
    torch.testing.assert_close(model(x), ref)
    with torch.no_grad():
        params[1].normal_()  # lora_b
    trained = model(x).detach()
    merge_lora(model)
    assert isinstance(model.q_proj, torch.nn.Linear)
    torch.testing.assert_close(model(x), trained, atol=1e-5, rtol=1e-5)


def test_collate_aligns_logit_positions():
    ex = {
        "tokens": torch.tensor([5, 6, 7, 8, 9], dtype=torch.int32),
        "prompt_len": 2,
        "topk_ids": torch.tensor([[7], [8], [9]], dtype=torch.int32),
        "topk_logprobs": torch.zeros(3, 1, dtype=torch.float16),
    }
    b = collate([ex])
    assert b["cols"].tolist() == [1, 2, 3]  # logits at 1 predict token 2 (=7), ...
    assert b["targets"].tolist() == [7, 8, 9]


def test_distillation_raises_acceptance(tiny_dir, tiny_draft_dir, tmp_path):
    rng = random.Random(0)
    prompts = [[rng.randrange(320) for _ in range(rng.randint(3, 20))] for _ in range(600)]
    target = load_model(tiny_dir, torch.float32, "cpu")
    llm = LLM(target, dtype="fp32", device="cpu", num_blocks=4096, max_num_seqs=256)
    data = generate(
        llm, prompts[:500], SamplingParams(temperature=1.0, max_tokens=48, ignore_eos=True, logprobs=20)
    )
    assert all(d["topk_ids"].shape == (48, 20) for d in data)
    os.makedirs(tmp_path / "data")
    torch.save(data, tmp_path / "data" / "shard_00000.pt")

    def alpha(draft_path):
        lm = LLM(
            target,
            load_model(draft_path, torch.float32, "cpu"),
            dtype="fp32",
            device="cpu",
            num_blocks=4096,
            max_num_seqs=128,
            num_speculative_tokens=4,
            seed=5,
        )
        lm.generate(prompts[500:], SamplingParams(temperature=1.0, max_tokens=32, ignore_eos=True))
        return lm.spec.alpha

    out = str(tmp_path / "distilled")
    args = build_parser().parse_args(
        [
            "--draft",
            tiny_draft_dir,
            "--data",
            str(tmp_path / "data"),
            "--out",
            out,
            "--lr",
            "3e-3",
            "--lora-r",
            "0",
            "--epochs",
            "3",
            "--batch-tokens",
            "2048",
            "--grad-accum",
            "1",
            "--device",
            "cpu",
            "--log-every",
            "1000",
            "--eval-frac",
            "0.05",
        ]
    )
    log = train(args)
    assert log["after"]["kl"] < log["before"]["kl"]
    a0, a1 = alpha(tiny_draft_dir), alpha(out)
    assert a1 > a0 + 0.04, (a0, a1)  # held-out prompts, measured by the engine
