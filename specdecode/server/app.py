"""OpenAI-compatible HTTP server.

    python -m specdecode.server --model models/Qwen3-1.7B --draft models/Qwen3-0.6B --port 8000

Endpoints: POST /v1/chat/completions, POST /v1/completions (both with ``stream``),
GET /v1/models, GET /metrics (Prometheus), GET /health.

Concurrency model: the engine loop runs in ONE background thread that owns the
engine (GPU work would block the asyncio event loop). Each request gets an
``asyncio.Queue``; the loop pushes ``StepOutput``s into it with
``call_soon_threadsafe`` and the HTTP handler streams from it. The model is never
called from a request handler.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from specdecode.engine import LLM, SamplingParams

from .metrics import EngineMetrics

log = logging.getLogger("specdecode.server")


class AsyncEngine:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.inbox: queue.Queue = queue.Queue()
        self.streams: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self.metrics = EngineMetrics()
        self._last_emit: dict[int, float] = {}
        self._stop = threading.Event()
        self.heartbeat = time.time()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="engine-loop", daemon=True)
        self._stats: dict = llm.stats()

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=10)

    @property
    def alive(self) -> bool:
        return self.thread.is_alive() and self.error is None and time.time() - self.heartbeat < 30

    async def submit(self, prompt_ids: list[int], params: SamplingParams) -> tuple[int, asyncio.Queue]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.inbox.put(("add", prompt_ids, params, loop, q, fut, time.perf_counter()))
        sid = await asyncio.wrap_future(fut)
        return sid, q

    def abort(self, seq_id: int) -> None:
        self.inbox.put(("abort", seq_id))

    def stats(self) -> dict:
        return self._stats

    # ------------------------------------------------------------- engine thread
    def _drain(self, block: bool) -> None:
        try:
            item = self.inbox.get(timeout=0.05) if block else self.inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            if item[0] == "add":
                _, ids, params, loop, q, fut, t_arrival = item
                try:
                    sid = self.llm.add_request(ids, params, arrival_time=t_arrival)
                    self.streams[sid] = (loop, q)
                    fut.set_result(sid)
                except Exception as e:  # bad request (e.g. too long)
                    fut.set_exception(e)
            elif item[0] == "abort":
                sid = item[1]
                self.llm.abort(sid)
                self.llm.seqs.pop(sid, None)
                self.streams.pop(sid, None)
                self._last_emit.pop(sid, None)
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                return

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self.heartbeat = time.time()
                self._drain(block=not self.llm.has_unfinished())
                if not self.llm.has_unfinished():
                    self._stats = self.llm.stats()
                    continue
                outs = self.llm.step()
                now = time.perf_counter()
                for o in outs:
                    self._observe(o, now)
                    target = self.streams.get(o.seq_id)
                    if target is not None:
                        loop, q = target
                        loop.call_soon_threadsafe(q.put_nowait, o)
                    if o.finished:
                        self.streams.pop(o.seq_id, None)
                        self.llm.pop_finished(o.seq_id)
                self._stats = self.llm.stats()
        except BaseException as e:  # surface in /health instead of dying silently
            log.exception("engine loop crashed")
            self.error = e
            for loop, q in self.streams.values():
                loop.call_soon_threadsafe(q.put_nowait, e)

    def _observe(self, o, now: float) -> None:
        s = self.llm.seqs.get(o.seq_id)
        if s is None:
            return
        m = self.metrics
        m.generated_tokens_total += len(o.new_token_ids)
        last = self._last_emit.get(o.seq_id)
        if last is None:
            m.ttft.observe(now - s.arrival_time)
        else:
            gap, k = now - last, len(o.new_token_ids)
            m.emission_gap.observe(gap)
            for _ in range(k):  # per-token ITL: a speculative emission's gap is shared by its k tokens
                m.itl.observe(gap / k)
        self._last_emit[o.seq_id] = now
        if o.finished:
            self._last_emit.pop(o.seq_id, None)
            m.requests_total += 1
            m.e2e.observe(now - s.arrival_time)
            if s.num_output_tokens > 1 and s.first_token_time is not None:
                m.tpot.observe((now - s.first_token_time) / (s.num_output_tokens - 1))


# --------------------------------------------------------------------- helpers
def _params(body: dict) -> SamplingParams:
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 256
    if body.get("n", 1) != 1:
        raise HTTPException(400, "only n=1 is supported")
    return SamplingParams(
        temperature=float(body.get("temperature", 1.0)),
        top_p=float(body.get("top_p", 1.0)),
        top_k=int(body.get("top_k", -1)),
        max_tokens=int(max_tokens),
        ignore_eos=bool(body.get("ignore_eos", False)),
        stop_token_ids=tuple(body.get("stop_token_ids", ())),
    )


class Detokenizer:
    """Incremental decoding that never emits half a UTF-8 character."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.sent = ""

    def push(self, new_ids: list[int]) -> str:
        self.ids.extend(new_ids)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            return ""
        delta, self.sent = text[len(self.sent) :], text
        return delta

    def flush(self) -> str:
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        delta, self.sent = text[len(self.sent) :], text
        return delta


def _sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def create_app(llm: LLM, model_name: str = "specdecode", tokenizer=None) -> FastAPI:
    engine = AsyncEngine(llm)
    tok = tokenizer or llm.tokenizer
    if tok is None:
        raise ValueError("the server needs a tokenizer")

    @asynccontextmanager
    async def lifespan(app):
        engine.start()
        yield
        engine.stop()

    app = FastAPI(title="SpecDecode", lifespan=lifespan)
    app.state.engine = engine

    async def run(prompt_ids, params, kind: str, stream: bool, request: Request):
        rid = f"{'chatcmpl' if kind == 'chat' else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        try:
            sid, q = await engine.submit(prompt_ids, params)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        detok = Detokenizer(tok)
        obj = "chat.completion.chunk" if kind == "chat" else "text_completion"

        def chunk(text: str | None, finish: str | None, first: bool = False):
            if kind == "chat":
                delta = {"role": "assistant", "content": ""} if first else ({"content": text} if text else {})
                choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": text or "", "logprobs": None, "finish_reason": finish}
            return {"id": rid, "object": obj, "created": created, "model": model_name, "choices": [choice]}

        async def events():
            n_out, finish = 0, None
            try:
                if kind == "chat":
                    yield _sse(chunk(None, None, first=True))
                while True:
                    o = await q.get()
                    if isinstance(o, BaseException):
                        raise o
                    n_out += len(o.new_token_ids)
                    text = detok.push(o.new_token_ids)
                    if o.finished:
                        text += detok.flush()
                        finish = o.finish_reason
                    if text:
                        yield _sse(chunk(text, None))
                    if o.finished:
                        break
                final = chunk(None, finish)
                final["usage"] = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": n_out,
                    "total_tokens": len(prompt_ids) + n_out,
                }
                yield _sse(final)
                yield "data: [DONE]\n\n"
            finally:
                if finish is None:  # client went away mid-stream
                    engine.abort(sid)

        if stream:
            return StreamingResponse(events(), media_type="text/event-stream")

        n_out, finish = 0, None
        while True:
            if await request.is_disconnected():
                engine.abort(sid)
                raise HTTPException(499, "client disconnected")
            o = await q.get()
            if isinstance(o, BaseException):
                raise HTTPException(500, f"engine error: {o}")
            n_out += len(o.new_token_ids)
            detok.push(o.new_token_ids)
            if o.finished:
                finish = o.finish_reason
                break
        detok.flush()
        text = detok.sent
        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": n_out,
            "total_tokens": len(prompt_ids) + n_out,
        }
        if kind == "chat":
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": None,
                "finish_reason": finish,
            }
            return {
                "id": rid,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [choice],
                "usage": usage,
            }
        choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": finish}
        return {
            "id": rid,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [choice],
            "usage": usage,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        msgs = body.get("messages")
        if not msgs:
            raise HTTPException(400, "messages is required")
        kw = {"enable_thinking": bool(body.get("enable_thinking", False))}
        try:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)
        except TypeError:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict):  # newer transformers may return a BatchEncoding
            ids = ids["input_ids"]
        return await run(list(ids), _params(body), "chat", bool(body.get("stream")), request)

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt")
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            ids = prompt  # pre-tokenised (the benchmark harness sends fixed token prompts)
        elif isinstance(prompt, str):
            ids = tok.encode(prompt)
        else:
            raise HTTPException(400, "prompt must be a string or a list of token ids")
        return await run(list(ids), _params(body), "completion", bool(body.get("stream")), request)

    @app.get("/v1/models")
    async def models():
        data = [
            {"id": model_name, "object": "model", "created": 0, "owned_by": "specdecode", "role": "target"}
        ]
        if llm.draft is not None:
            data.append(
                {
                    "id": llm.draft_path or f"{model_name}-draft",
                    "object": "model",
                    "created": 0,
                    "owned_by": "specdecode",
                    "role": "draft",
                    "num_speculative_tokens": llm.gamma,
                }
            )
        return {"object": "list", "data": data}

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(
            engine.metrics.render(engine.stats()), media_type="text/plain; version=0.0.4"
        )

    @app.get("/health")
    async def health():
        if engine.alive:
            return {"status": "ok"}
        return JSONResponse({"status": "dead", "error": repr(engine.error)}, status_code=503)

    return app
