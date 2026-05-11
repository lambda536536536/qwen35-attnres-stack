#!/usr/bin/env python3
"""Apply vLLM package patch for CLI/server workflows.

This copies the external AttnRes module into `vllm.model_executor.models` and
adds registry entries if they are not already present.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen3_5_attn_res.vllm.registration import VLLM_ARCHITECTURE_REGISTRY

SOURCE = ROOT / "src" / "qwen3_5_attn_res" / "vllm" / "qwen3_5_attn_res.py"


def insert_before_marker(text: str, marker: str, lines: list[str]) -> str:
    missing = [line for line in lines if line not in text]
    if not missing:
        return text
    idx = text.find(marker)
    if idx < 0:
        raise RuntimeError(f"registry marker not found: {marker}")
    return text[:idx] + "".join(missing) + text[idx:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vllm-models-dir",
        required=True,
        type=Path,
        help="Path to site-packages/vllm/model_executor/models",
    )
    args = parser.parse_args()

    target_module = args.vllm_models_dir / "qwen3_5_attn_res.py"
    shutil.copyfile(SOURCE, target_module)
    print(f"copied {SOURCE} -> {target_module}")

    registry_path = args.vllm_models_dir / "registry.py"
    text = registry_path.read_text(encoding="utf-8")

    text_generation_lines = []
    multimodal_lines = []
    for arch, target in VLLM_ARCHITECTURE_REGISTRY.items():
        class_name = target.split(":")[-1]
        line = f'    "{arch}": ("qwen3_5_attn_res", "{class_name}"),\n'
        if arch.endswith("ForCausalLM"):
            text_generation_lines.append(line)
        else:
            multimodal_lines.append(line)

    text = insert_before_marker(text, '    "RWForCausalLM"', text_generation_lines)
    text = insert_before_marker(text, '    "RForConditionalGeneration"', multimodal_lines)
    registry_path.write_text(text, encoding="utf-8")
    print(f"patched {registry_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
