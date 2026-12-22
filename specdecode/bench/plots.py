"""Plots, generated from result JSON only (never by hand).

    python -m specdecode.bench.plots --results bench_results --out docs/img

Makes whichever plots the available results support:
  throughput_vs_batch.png   offline.json: our engine vs HF (vs vLLM if present)
  spec_speedup_vs_batch.png spec_sweep.json: speed-up vs batch size per gamma (crossover at 1.0)
  spec_tokens_per_pass.png  spec_sweep.json: measured vs predicted tokens per target pass
  online_latency.png        online_*.json: TTFT / TPOT p50 vs request rate per server
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def latest(results: str, prefix: str) -> dict | None:
    files = sorted(glob.glob(os.path.join(results, f"{prefix}_*.json")))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)


def _subtitle(res: dict) -> str:
    env = res["env"]
    warn = (
        "  |  SYNTHETIC PROMPTS (not valid for speculative claims)"
        if res.get("workload") == "synthetic"
        else ""
    )
    return f"{env.get('gpu') or 'CPU'} | torch {env.get('torch')} | CUDA {env.get('cuda')}{warn}"


def plot_offline(res: dict, out: str, plt) -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    for engine, by_b in res["results"].items():
        if not isinstance(by_b, dict) or engine.startswith("speedup"):
            continue
        bs = sorted(int(b) for b in by_b)
        ax.plot(bs, [by_b[str(b)]["tok_s"]["p50"] for b in bs], marker="o", label=engine)
    ax.set(xscale="log", xlabel="batch size", ylabel="tokens/s (p50)", title="Throughput vs batch size")
    ax.set_xticks(bs, [str(b) for b in bs])
    ax.legend()
    ax.grid(alpha=0.3)
    fig.suptitle(_subtitle(res), fontsize=8)
    path = os.path.join(out, "throughput_vs_batch.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


def plot_spec(res: dict, out: str, plt) -> list[str]:
    paths = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for g, by_b in res["sweep"].items():
        bs = sorted(int(b) for b in by_b if b.isdigit())
        ax.plot(bs, [by_b[str(b)]["speedup"] for b in bs], marker="o", label=f"gamma={g}")
    ax.axhline(1.0, color="k", lw=1, ls="--")
    ax.set(
        xscale="log",
        xlabel="batch size",
        ylabel="speed-up vs no speculation",
        title="Where speculative decoding stops paying off",
    )
    ax.set_xticks(bs, [str(b) for b in bs])
    ax.legend()
    ax.grid(alpha=0.3)
    fig.suptitle(_subtitle(res), fontsize=8)
    fig.tight_layout()
    paths.append(os.path.join(out, "spec_speedup_vs_batch.png"))
    fig.savefig(paths[-1], dpi=150)

    fig, ax = plt.subplots(figsize=(5, 4))
    gs = sorted(int(g) for g in res["sweep"])
    meas, pred = [], []
    for g in gs:
        by_b = res["sweep"][str(g)]
        b = min(int(x) for x in by_b if x.isdigit())
        st = by_b[str(b)]["engine_stats"]["speculative"]
        meas.append(st["measured_tokens_per_step"])
        pred.append(st["predicted_tokens_per_step"])
    ax.plot(gs, pred, marker="s", ls="--", label="predicted (1-a^(g+1))/(1-a)")
    ax.plot(gs, meas, marker="o", label="measured")
    ax.set(xlabel="gamma (draft length)", ylabel="tokens per target pass", title="Acceptance vs theory")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    paths.append(os.path.join(out, "spec_tokens_per_pass.png"))
    fig.savefig(paths[-1], dpi=150)
    return paths


def plot_online(results: str, out: str, plt) -> str | None:
    files = sorted(glob.glob(os.path.join(results, "online_*.json")))
    if not files:
        return None
    by_label = {}
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        by_label[d["label"]] = d  # latest per label wins (files are time-sorted)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, d in by_label.items():
        rates = sorted(float(r) for r in d["by_rate"])
        axes[0].plot(
            rates,
            [d["by_rate"][str(r)]["ttft_s"].get("p50", float("nan")) * 1e3 for r in rates],
            marker="o",
            label=label,
        )
        axes[1].plot(
            rates,
            [d["by_rate"][str(r)]["tpot_s"].get("p50", float("nan")) * 1e3 for r in rates],
            marker="o",
            label=label,
        )
    axes[0].set(
        xlabel="request rate (req/s)", ylabel="TTFT p50 (ms)", yscale="log", title="Time to first token"
    )
    axes[1].set(xlabel="request rate (req/s)", ylabel="TPOT p50 (ms)", title="Time per output token")
    for a in axes:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out, "online_latency.png")
    fig.savefig(path, dpi=150)
    return path


def main(argv=None) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="bench_results")
    ap.add_argument("--out", default="docs/img")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    made = []
    if (r := latest(args.results, "offline")) is not None:
        made.append(plot_offline(r, args.out, plt))
    if (r := latest(args.results, "spec_sweep")) is not None:
        made += plot_spec(r, args.out, plt)
    if (p := plot_online(args.results, args.out, plt)) is not None:
        made.append(p)
    print("\n".join(made) or "no results found")
    return made


if __name__ == "__main__":
    main()
