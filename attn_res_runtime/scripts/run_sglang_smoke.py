#!/usr/bin/env python3
"""Run an SGLang Engine load/generate smoke test."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def read_architecture(model_path: str) -> str | None:
    cfg_path = Path(model_path) / "config.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    architectures = data.get("architectures") or []
    return architectures[0] if architectures else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--architecture")
    parser.add_argument("--port", type=int, default=8904)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--quantization")
    parser.add_argument("--mem-fraction-static", type=float, default=0.3)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--sampling-backend")
    parser.add_argument("--print-command-only", action="store_true")
    parser.add_argument(
        "--disable-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    current_architecture = read_architecture(args.model_path)
    architecture = args.architecture or current_architecture
    if architecture is None:
        raise SystemExit("No architecture found in config.json; pass --architecture.")
    if current_architecture and architecture != current_architecture:
        raise SystemExit(
            "Requested architecture differs from config.json. "
            "Create a model config copy before running SGLang smoke."
        )

    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp/qwen3_5_attn_res_flashinfer")
    os.environ.setdefault("SGLANG_EXTERNAL_MODEL_PACKAGE", "qwen3_5_attn_res.sglang")

    if args.print_command_only:
        print("export FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer")
        print("export SGLANG_EXTERNAL_MODEL_PACKAGE=qwen3_5_attn_res.sglang")
        command = (
            "python -m sglang.launch_server "
            f"--model-path {args.model_path} --tp {args.tp} --port {args.port} "
            "--trust-remote-code "
            f"--context-length {args.context_length} "
            f"--mem-fraction-static {args.mem_fraction_static}"
        )
        if args.quantization:
            command += f" --quantization {args.quantization}"
        if args.disable_cuda_graph:
            command += " --disable-cuda-graph"
        print(command)
        return 0

    from sglang import Engine

    print(f"model_path: {args.model_path}")
    print(f"architecture: {architecture}")
    print(f"tp_size: {args.tp}")
    print(f"quantization: {args.quantization}")

    engine = Engine(
        model_path=args.model_path,
        trust_remote_code=True,
        tp_size=args.tp,
        dtype=args.dtype,
        quantization=args.quantization,
        sampling_backend=args.sampling_backend,
        mem_fraction_static=args.mem_fraction_static,
        context_length=args.context_length,
        disable_cuda_graph=args.disable_cuda_graph,
        max_running_requests=1,
        log_level="info",
    )
    try:
        output = engine.generate(
            prompt=args.prompt,
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": args.max_new_tokens,
                "ignore_eos": True,
            },
        )
        print(output)
    finally:
        engine.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
