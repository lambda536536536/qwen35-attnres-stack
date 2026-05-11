#!/usr/bin/env python3
"""Run a vLLM AttnRes load/generate smoke test.

By default this script does not modify the model directory. If
`--architecture` differs from the model's current `config.json`, pass
`--patch-config` to temporarily patch and restore the config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--architecture")
    parser.add_argument(
        "--patch-config",
        action="store_true",
        help="Temporarily patch config.json architectures and restore it afterward.",
    )
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--quantization")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument(
        "--runtime-register",
        action="store_true",
        help="Register project model classes at runtime instead of relying on a patched vLLM registry.",
    )
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    if args.runtime_register:
        from qwen3_5_attn_res.vllm.registration import register_vllm_attn_res_models

        register_vllm_attn_res_models()

    cfg_path = Path(args.model_path) / "config.json"
    original = json.loads(cfg_path.read_text(encoding="utf-8"))
    current_architectures = original.get("architectures") or []
    architecture = args.architecture or (
        current_architectures[0] if current_architectures else None
    )
    if architecture is None:
        raise SystemExit("No architecture found in config.json; pass --architecture.")

    should_patch = current_architectures != [architecture]
    if should_patch and not args.patch_config:
        raise SystemExit(
            "Requested architecture differs from config.json. "
            "Use --patch-config or create a model config copy."
        )

    if should_patch:
        modified = dict(original)
        modified["architectures"] = [architecture]
        cfg_path.write_text(json.dumps(modified, indent=2), encoding="utf-8")

    try:
        print(f"model_path: {args.model_path}")
        print(f"architecture: {architecture}")
        print(f"tensor_parallel_size: {args.tp}")
        print(f"quantization: {args.quantization}")
        llm = LLM(
            model=args.model_path,
            trust_remote_code=True,
            tensor_parallel_size=args.tp,
            dtype="bfloat16",
            quantization=args.quantization,
            enforce_eager=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=1,
        )
        outputs = llm.generate(
            [args.prompt], SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
        )
        print(outputs[0].outputs[0].text)
    finally:
        if should_patch:
            cfg_path.write_text(json.dumps(original, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
