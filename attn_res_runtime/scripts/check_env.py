#!/usr/bin/env python3
"""Print environment information relevant to Qwen3.5 AttnRes."""

from __future__ import annotations

import importlib
import sys


def probe_module(name: str) -> None:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        print(f"{name}: unavailable ({type(exc).__name__}: {exc})")
        return
    version = getattr(module, "__version__", "unknown")
    path = getattr(module, "__file__", "built-in")
    print(f"{name}: version={version} path={path}")


def main() -> int:
    print(f"python: {sys.version}")
    for name in ("torch", "transformers", "vllm", "sglang"):
        probe_module(name)

    try:
        import torch

        print(f"cuda_available: {torch.cuda.is_available()}")
        print(f"cuda_device_count: {torch.cuda.device_count()}")
        for idx in range(torch.cuda.device_count()):
            print(f"cuda_device_{idx}: {torch.cuda.get_device_name(idx)}")
    except Exception as exc:
        print(f"cuda probe failed: {type(exc).__name__}: {exc}")

    for name in (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "vllm.model_executor.models.qwen3_5",
        "sglang.srt.models.qwen3_5",
    ):
        probe_module(name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

