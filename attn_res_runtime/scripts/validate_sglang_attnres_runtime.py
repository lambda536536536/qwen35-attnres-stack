#!/usr/bin/env python3
"""Probe AttnResOperator runtime calls through SGLang Engine."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def summarize(records: list[dict]) -> dict:
    return {
        "total_calls": len(records),
        "calls_by_n_src": {
            str(k): v for k, v in sorted(Counter(item["n_src"] for item in records).items())
        },
        "pids": sorted({item["pid"] for item in records}),
        "first_calls": records[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--trace-jsonl", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=0.35)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--sampling-backend")
    parser.add_argument(
        "--disable-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp/qwen3_5_attn_res_flashinfer")
    os.environ.setdefault("SGLANG_EXTERNAL_MODEL_PACKAGE", "qwen3_5_attn_res.sglang")
    args.trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.trace_jsonl.write_text("", encoding="utf-8")
    os.environ["QWEN35_ATTNRES_PROBE_JSONL"] = str(args.trace_jsonl)

    from sglang import Engine

    engine = Engine(
        model_path=args.model_path,
        trust_remote_code=True,
        tp_size=args.tp,
        dtype=args.dtype,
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
    finally:
        engine.shutdown()

    records = read_records(args.trace_jsonl)
    result = {
        "model_path": args.model_path,
        "prompt": args.prompt,
        "generation_text": output.get("text") if isinstance(output, dict) else str(output),
        "runtime": summarize(records),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
