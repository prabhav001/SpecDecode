"""Train the draft to imitate the target (Route A: distil the small model).

    python -m specdecode.draft_training.train --draft models/Qwen3-0.6B --data data/distill \
        --out checkpoints/qwen3-0.6b-distilled --lora-r 64 --epochs 1 --lr 2e-4

Full fine-tuning (``--lora-r 0``) of a 0.6B model needs ~10 GB+ with AdamW; on an
8 GB laptop GPU use LoRA (default) + gradient checkpointing. The merged result is
saved as a normal safetensors checkpoint the engine loads as ``draft=``.

The LM-head loss is computed in chunks against detached hidden states, so the
[tokens x 152k] logits tensor never exists all at once.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from specdecode.draft_training.data import batches, load_shards
from specdecode.draft_training.lora import apply_lora, merge_lora
from specdecode.draft_training.loss import topk_kl
from specdecode.engine import load_model, save_model


def chunked_loss_backward(model, h_sel, batch, ce_weight: float, chunk: int, scale: float = 1.0):
    """Backprop the head loss chunk by chunk; returns (loss, top1 agreement)."""
    hd = h_sel.detach().requires_grad_(True)
    M = hd.shape[0]
    total, agree = 0.0, 0
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        logits = model.compute_logits(hd[s:e])
        loss = topk_kl(
            logits, batch["topk_ids"][s:e], batch["topk_logprobs"][s:e], ce_weight, batch["targets"][s:e]
        ) * ((e - s) / M)
        (loss * scale).backward()
        total += loss.item()
        agree += (logits.argmax(-1) == batch["topk_ids"][s:e, 0]).sum().item()
    h_sel.backward(hd.grad)
    return total, agree / M


@torch.no_grad()
def evaluate(model, examples, max_tokens, device, chunk) -> dict:
    model.eval()
    tot, agree, n = 0.0, 0, 0
    for batch in batches(examples, max_tokens, shuffle=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.forward_hidden(batch["input_ids"])
            h_sel = h[batch["rows"], batch["cols"]]
            for s in range(0, h_sel.shape[0], chunk):
                logits = model.compute_logits(h_sel[s : s + chunk])
                m = logits.shape[0]
                tot += (
                    topk_kl(
                        logits, batch["topk_ids"][s : s + chunk], batch["topk_logprobs"][s : s + chunk], 0.0
                    ).item()
                    * m
                )
                agree += (logits.argmax(-1) == batch["topk_ids"][s : s + chunk, 0]).sum().item()
                n += m
    model.train()
    return {"kl": tot / n, "top1_agreement": agree / n}


def train(args) -> dict:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    examples = load_shards(args.data)
    n_eval = max(1, int(len(examples) * args.eval_frac))
    eval_ex, train_ex = examples[:n_eval], examples[n_eval:]

    lora = args.lora_r > 0
    dtype = torch.bfloat16 if (lora and device.type == "cuda") else torch.float32
    model = load_model(args.draft, dtype, device)
    if lora:
        params = apply_lora(model, args.lora_r, args.lora_alpha)
    else:
        params = [p for p in model.parameters()]
        for p in params:
            p.requires_grad_(True)
    model.gradient_checkpointing = args.grad_ckpt
    model.train()

    steps_per_epoch = sum(1 for _ in batches(train_ex, args.batch_tokens, seed=0))
    total_steps = max(1, steps_per_epoch * args.epochs // args.grad_accum)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    warmup = max(1, int(total_steps * 0.03))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))
    )

    log = {"before": evaluate(model, eval_ex, args.batch_tokens, device, args.head_chunk), "train": []}
    print(
        f"eval before: {log['before']}  ({len(train_ex)} train / {len(eval_ex)} eval sequences, "
        f"{total_steps} optimizer steps)"
    )
    step, micro, t0 = 0, 0, time.time()
    for epoch in range(args.epochs):
        for batch in batches(train_ex, args.batch_tokens, seed=args.seed + epoch):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = model.forward_hidden(batch["input_ids"])
                h_sel = h[batch["rows"], batch["cols"]]
                loss, agree = chunked_loss_backward(
                    model, h_sel, batch, args.ce_weight, args.head_chunk, 1.0 / args.grad_accum
                )
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                rec = {
                    "step": step,
                    "loss": loss,
                    "top1": agree,
                    "lr": sched.get_last_lr()[0],
                    "elapsed_s": time.time() - t0,
                }
                log["train"].append(rec)
                print(rec)
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    log["after"] = evaluate(model, eval_ex, args.batch_tokens, device, args.head_chunk)
    print(f"eval after: {log['after']}")
    if lora:
        merge_lora(model)
    model.eval()
    if args.out:
        save_model(model, args.out, src_dir=args.draft)
        with open(os.path.join(args.out, "distill_log.json"), "w") as f:
            json.dump({"args": vars(args), **log}, f, indent=2)
    return log


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=64, help="0 = full fine-tune")
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--head-chunk", type=int, default=2048)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-frac", type=float, default=0.02)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    return ap


if __name__ == "__main__":
    train(build_parser().parse_args())
