"""Every benchmark script runs end to end on the tiny CPU models and writes JSON."""

import json
import os

import pytest

COMMON = ["--dtype", "fp32", "--device", "cpu", "--runs", "2", "--warmup", "1"]


def test_offline_vs_hf(tiny_dir, tmp_path):
    from specdecode.bench import offline

    out = str(tmp_path / "offline_1.json")
    offline.main(
        [
            "--model",
            tiny_dir,
            *COMMON,
            "--synthetic",
            "8:16:8",
            "--output-len",
            "8",
            "--batch-sizes",
            "1",
            "4",
            "--out",
            out,
        ]
    )
    d = json.load(open(out))
    assert set(d["results"]) == {"specdecode", "hf", "speedup_vs_hf"}
    assert d["results"]["specdecode"]["4"]["tok_s"]["p50"] > 0
    assert "torch" in d["env"] and "git" in d["env"]
    assert len(d["results"]["specdecode"]["1"]["runs"]) == 2  # raw per-run timings kept


def test_spec_sweep_and_plots(tiny_dir, tiny_draft_dir, tmp_path):
    from specdecode.bench import offline, plots, spec_sweep

    spec_sweep.main(
        [
            "--allow-synthetic",  # smoke test on random tiny models; real runs must use --prompts
            "--model",
            tiny_dir,
            "--draft",
            tiny_draft_dir,
            *COMMON,
            "--synthetic",
            "8:16:8",
            "--output-len",
            "8",
            "--gammas",
            "2",
            "4",
            "--batch-sizes",
            "1",
            "4",
            "--out",
            str(tmp_path / "spec_sweep_1.json"),
        ]
    )
    d = json.load(open(tmp_path / "spec_sweep_1.json"))
    st = d["sweep"]["4"]["1"]["engine_stats"]["speculative"]
    assert st["gamma"] == 4 and "predicted_tokens_per_step" in st
    offline.main(
        [
            "--model",
            tiny_dir,
            *COMMON,
            "--synthetic",
            "4:8:4",
            "--output-len",
            "4",
            "--engines",
            "specdecode",
            "--batch-sizes",
            "1",
            "2",
            "--out",
            str(tmp_path / "offline_1.json"),
        ]
    )
    made = plots.main(["--results", str(tmp_path), "--out", str(tmp_path / "img")])
    assert {os.path.basename(p) for p in made} == {
        "throughput_vs_batch.png",
        "spec_speedup_vs_batch.png",
        "spec_tokens_per_pass.png",
    }


def test_prefix_benchmark(tiny_dir, tmp_path):
    from specdecode.bench import prefix

    prefix.main(
        [
            "--model",
            tiny_dir,
            "--dtype",
            "fp32",
            "--device",
            "cpu",
            "--prefix-len",
            "256",
            "--suffix-len",
            "8",
            "--n",
            "4",
            "--out",
            str(tmp_path / "prefix.json"),
        ]
    )
    d = json.load(open(tmp_path / "prefix.json"))
    assert d["prefix_cache"]["hit_rate"] > 0.5 and d["no_prefix_cache"]["hit_rate"] == 0


def test_regression_check_catches_slowdown(tiny_dir, tmp_path, monkeypatch):
    from specdecode.bench import check

    base = str(tmp_path / "baseline.json")
    args = [
        "--model",
        tiny_dir,
        *COMMON,
        "--synthetic",
        "4:16:16",
        "--output-len",
        "16",
        "--batch-sizes",
        "1",
        "--baseline",
        base,
        "--out",
        str(tmp_path / "check.json"),
    ]
    assert check.main([*args, "--update-baseline"]) == 0
    assert check.main([*args, "--tolerance", "1.0"]) == 0  # CPU timing noise: generous here
    monkeypatch.setenv("SPECDECODE_INJECT_SLEEP_MS", "30")  # a deliberately slowed build
    assert check.main(args) == 1
    assert json.load(open(tmp_path / "check.json"))["failures"]


def test_online_benchmark_against_our_server(tiny_dir, tmp_path):
    import threading
    import time

    import httpx
    import torch
    import uvicorn

    from specdecode.bench import online
    from specdecode.engine import LLM, load_model
    from specdecode.engine.tokenizer import ByteTokenizer
    from specdecode.server.app import create_app
    from tests.test_server import _free_port

    llm = LLM(
        load_model(tiny_dir, torch.float32, "cpu"),
        dtype="fp32",
        device="cpu",
        num_blocks=512,
        tokenizer=ByteTokenizer(),
    )
    port = _free_port()
    srv = uvicorn.Server(
        uvicorn.Config(create_app(llm, "tiny"), host="127.0.0.1", port=port, log_level="warning")
    )
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            httpx.get(base + "/health")
            break
        except httpx.HTTPError:
            time.sleep(0.05)
    try:
        online.main(
            [
                "--allow-synthetic",
                "--base-url",
                base,
                "--label",
                "tiny",
                "--synthetic",
                "8:16:8",
                "--vocab",
                "256",
                "--output-len",
                "8",
                "--rates",
                "20",
                "50",
                "--num-requests",
                "10",
                "--out",
                str(tmp_path / "online_tiny.json"),
            ]
        )
    finally:
        srv.should_exit = True
        th.join(timeout=10)
    d = json.load(open(tmp_path / "online_tiny.json"))
    a = d["by_rate"]["20.0"]
    assert a["completed"] == 10 and a["errors"] == 0 and a["ttft_s"]["p50"] > 0
    assert a["tpot_s"]["n"] == 10 and a["tokens_estimated"] == 0  # our server reports usage
    assert d["workload"] == "synthetic"


@pytest.mark.parametrize("name", ["env"])
def test_env_records_versions(name):
    from specdecode.bench.env import collect_env, gpu_peak_bandwidth_gbs

    env = collect_env()
    assert env["torch"] and "commit" in env["git"]
    assert gpu_peak_bandwidth_gbs("NVIDIA GeForce RTX 4060 Laptop GPU") == 256
    assert gpu_peak_bandwidth_gbs("NVIDIA GeForce RTX 4090") == 1008


# ------------------------------------------------------------------ measurement-bug regressions
def test_speculative_benchmark_refuses_synthetic_prompts(tiny_dir, tiny_draft_dir, tmp_path):
    from specdecode.bench import offline, spec_sweep
    from specdecode.bench.common import SyntheticWorkloadError

    args = ["--model", tiny_dir, "--draft", tiny_draft_dir, *COMMON, "--out", str(tmp_path / "x.json")]
    with pytest.raises(SyntheticWorkloadError, match="random-token"):
        offline.main([*args, "--engines", "specdecode", "--batch-sizes", "1"])
    with pytest.raises(SyntheticWorkloadError):
        spec_sweep.main([*args, "--gammas", "2", "--batch-sizes", "1"])


def test_online_refuses_synthetic_without_flag():
    from specdecode.bench import online

    with pytest.raises(SystemExit, match="real prompts"):
        online.main(["--base-url", "http://127.0.0.1:1"])


def test_hf_token_count_stops_at_eos_and_cap():
    from specdecode.bench.offline import count_generated

    rows = [[5, 6, 2, 0, 0], [5, 6, 7, 8, 9], [2, 0, 0, 0, 0]]
    assert count_generated(rows, {2}, [5, 5, 5]) == 3 + 5 + 1  # EOS counted, padding after it not
    assert count_generated(rows, {2}, [2, 4, 5]) == 2 + 4 + 1  # per-request caps respected
    assert count_generated(rows, set(), [5, 5, 5]) == 15  # ignore_eos


def test_offline_stops_naturally_unless_ignore_eos(our_model, prompts, hf_greedy):
    """Default: stop at EOS (no post-EOS repetition inflating acceptance); --ignore-eos forces length."""
    import argparse

    from specdecode.bench.offline import bench_specdecode
    from specdecode.bench.workloads import Request
    from specdecode.engine import LLM

    eos = hf_greedy[0][3]  # a token the model really emits early for prompt 0
    reqs = [Request(prompts[0], 64)]
    base = dict(temperature=0.0, warmup=0, runs=1)
    for ignore, expect in [(False, hf_greedy[0].index(eos) + 1), (True, 64)]:
        llm = LLM(our_model, dtype="fp32", device="cpu", num_blocks=256)
        llm.eos_ids = {eos}
        r = bench_specdecode(llm, reqs, 1, argparse.Namespace(ignore_eos=ignore, **base))
        assert r["runs"][0]["tokens"] == expect


def test_online_tpot_uses_reported_token_count():
    """A speculative server streams several tokens per chunk: chunk gaps are not per-token latency."""
    from specdecode.bench.online import request_record

    # 3 chunks 10 ms apart carrying 9 tokens in total (e.g. 1 + 4 + 4)
    rec = request_record(0.0, 0.03, [0.01, 0.02, 0.03], n_tokens=9)
    assert rec["tpot"] == pytest.approx(0.02 / 8)
    assert rec["emission_gaps"] == pytest.approx([0.01, 0.01])
    est = request_record(0.0, 0.03, [0.01, 0.02, 0.03], n_tokens=None)
    assert est["tokens_estimated"] and est["output_tokens"] == 3


def test_result_json_records_workload(tiny_dir, tmp_path):
    from specdecode.bench import offline

    out = str(tmp_path / "o.json")
    offline.main(
        [
            "--model",
            tiny_dir,
            *COMMON,
            "--synthetic",
            "2:8:4",
            "--max-tokens",
            "4",
            "--engines",
            "specdecode",
            "--batch-sizes",
            "1",
            "--out",
            out,
        ]
    )
    assert json.load(open(out))["workload"] == "synthetic"
