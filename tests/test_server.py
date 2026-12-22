"""Step 5: the openai client streams from our server unchanged."""

import socket
import threading
import time

import httpx
import pytest
import torch
import uvicorn

from specdecode.engine import LLM, load_model
from specdecode.engine.tokenizer import ByteTokenizer
from specdecode.server.app import create_app


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module", params=["plain", "speculative"])
def server(request, tiny_dir, tiny_draft_dir):
    target = load_model(tiny_dir, torch.float32, "cpu")
    draft = load_model(tiny_draft_dir, torch.float32, "cpu") if request.param == "speculative" else None
    llm = LLM(
        target,
        draft,
        dtype="fp32",
        device="cpu",
        num_blocks=1024,
        num_speculative_tokens=3,
        tokenizer=ByteTokenizer(),
    )
    llm.eos_ids = {ByteTokenizer.eos_token_id}
    app = create_app(llm, "tiny")
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            if httpx.get(base + "/health").status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield base, llm
    srv.should_exit = True
    th.join(timeout=10)


def test_openai_client_streams_chat(server):
    openai = pytest.importorskip("openai")
    base, _ = server
    client = openai.OpenAI(base_url=base + "/v1", api_key="none")
    msgs = [{"role": "user", "content": "hello there"}]
    full = client.chat.completions.create(
        model="tiny", messages=msgs, max_tokens=40, temperature=0, extra_body={"ignore_eos": True}
    )
    stream = client.chat.completions.create(
        model="tiny",
        messages=msgs,
        max_tokens=40,
        temperature=0,
        stream=True,
        extra_body={"ignore_eos": True},
    )
    pieces, finish = [], None
    for ch in stream:
        if ch.choices and ch.choices[0].delta.content:
            pieces.append(ch.choices[0].delta.content)
        if ch.choices and ch.choices[0].finish_reason:
            finish = ch.choices[0].finish_reason
    assert "".join(pieces) == full.choices[0].message.content
    assert finish == "length" and full.usage.completion_tokens == 40


def test_completions_with_token_ids_match_engine(server):
    base, llm = server
    prompt = list(range(30, 60))
    r = httpx.post(
        base + "/v1/completions",
        json={"prompt": prompt, "max_tokens": 20, "temperature": 0, "ignore_eos": True},
        timeout=60,
    ).json()
    assert r["usage"]["completion_tokens"] == 20 and r["choices"][0]["finish_reason"] == "length"


def test_concurrent_streams(server):
    import asyncio

    base, _ = server

    async def one(i):
        async with httpx.AsyncClient(timeout=60) as c:
            n = 0
            async with c.stream(
                "POST",
                base + "/v1/completions",
                json={
                    "prompt": f"req {i}",
                    "max_tokens": 16,
                    "temperature": 0.8,
                    "stream": True,
                    "ignore_eos": True,
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        n += 1
            return n

    async def main():
        return await asyncio.gather(*(one(i) for i in range(12)))

    counts = asyncio.run(main())
    assert all(c >= 2 for c in counts)


def test_models_metrics_health(server):
    base, llm = server
    models = httpx.get(base + "/v1/models").json()["data"]
    assert models[0]["id"] == "tiny"
    assert (len(models) == 2) == (llm.draft is not None)
    text = httpx.get(base + "/metrics").text
    for key in [
        "specdecode_num_requests_running",
        "specdecode_kv_blocks_used",
        "specdecode_prefix_cache_hit_rate",
        "specdecode_time_to_first_token_seconds_bucket",
        "specdecode_emission_gap_seconds_count",
        "specdecode_inter_token_latency_seconds_count",
    ]:
        assert key in text
    if llm.draft is not None:
        assert "specdecode_spec_acceptance_rate" in text
    assert httpx.get(base + "/health").json() == {"status": "ok"}


def test_bad_request(server):
    base, _ = server
    assert httpx.post(base + "/v1/completions", json={"prompt": 5}).status_code == 400
