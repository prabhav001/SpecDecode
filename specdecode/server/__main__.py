"""python -m specdecode.server --model models/Qwen3-1.7B [--draft models/Qwen3-0.6B] [--port 8000]"""

import argparse
import logging
import os

import uvicorn

from specdecode.engine import LLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--num-speculative-tokens", type=int, default=4)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--triton-rmsnorm", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.triton_rmsnorm:
        from specdecode.kernels.rmsnorm import enable_triton_rmsnorm

        enable_triton_rmsnorm()
    llm = LLM(
        args.model,
        args.draft,
        dtype=args.dtype,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        num_speculative_tokens=args.num_speculative_tokens,
        enable_prefix_caching=not args.no_prefix_caching,
    )
    from .app import create_app

    name = args.served_model_name or os.path.basename(os.path.normpath(args.model))
    uvicorn.run(create_app(llm, name), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
