"""Naive Hugging Face baseline server for the online benchmark.

    python -m specdecode.bench.hf_server --model models/Qwen3-1.7B --port 8001

Serves /v1/completions (stream only, token-id prompts) by running ``generate``
for ONE request at a time with a ``TextIteratorStreamer``: what you get without
an inference engine. Requests queue behind each other.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse


def create_app(model_path: str, dtype=torch.bfloat16) -> FastAPI:
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(dev).eval()
    lock = threading.Lock()
    app = FastAPI()
    name = model_path.rstrip("/").split("/")[-1]

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model"}]}

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        ids = body["prompt"] if isinstance(body["prompt"], list) else tok.encode(body["prompt"])
        n = int(body.get("max_tokens", 128))
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        x = torch.tensor([ids], device=dev)
        kw = dict(
            attention_mask=torch.ones_like(x),
            max_new_tokens=n,
            do_sample=False,
            streamer=streamer,
            pad_token_id=tok.pad_token_id or 0,
        )
        if body.get("ignore_eos"):
            kw["min_new_tokens"] = n

        result: dict = {}

        def work():
            with lock, torch.inference_mode():
                result["out"] = model.generate(x, **kw)

        worker = threading.Thread(target=work, daemon=True)
        worker.start()

        async def events():
            it = iter(streamer)
            loop = asyncio.get_running_loop()
            while True:
                piece = await loop.run_in_executor(None, next, it, None)
                if piece is None:
                    break
                if piece:
                    yield f"data: {json.dumps({'choices': [{'index': 0, 'text': piece}]})}\n\n"
            await loop.run_in_executor(None, worker.join)
            generated = int(result["out"].shape[1] - len(ids)) if "out" in result else 0
            usage = {"prompt_tokens": len(ids), "completion_tokens": generated}
            final = {
                "choices": [
                    {"index": 0, "text": "", "finish_reason": "length" if generated >= n else "stop"}
                ],
                "usage": usage,
                "created": int(time.time()),
            }
            yield f"data: {json.dumps(final)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    uvicorn.run(create_app(a.model), host="127.0.0.1", port=a.port)
