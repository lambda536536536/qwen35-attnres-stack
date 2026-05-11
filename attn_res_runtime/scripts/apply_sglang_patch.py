#!/usr/bin/env python3
"""Apply SGLang package patch for CLI/server workflows."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen3_5_attn_res.common.naming import CONDITIONAL_GENERATION_ARCHITECTURES

SOURCE = ROOT / "src" / "qwen3_5_attn_res" / "sglang" / "qwen3_5_attn_res.py"


def add_import_names(text: str, import_anchor: str) -> str:
    names = ",\n    ".join(CONDITIONAL_GENERATION_ARCHITECTURES)
    block = (
        "from sglang.srt.models.qwen3_5_attn_res import (\n"
        f"    {names},\n"
        ")\n"
    )
    if block in text:
        return text
    lines = text.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if import_anchor in line:
            lines.insert(idx + 1, block)
            return "".join(lines)
    raise RuntimeError(f"import anchor not found: {import_anchor}")


def add_model_list_names(text: str) -> str:
    for name in CONDITIONAL_GENERATION_ARCHITECTURES:
        item = f"        {name},\n"
        if item not in text:
            marker = "        Qwen3OmniMoeForConditionalGeneration,\n"
            text = text.replace(marker, item + marker)
    return text


def add_arch_list_names(text: str) -> str:
    for name in CONDITIONAL_GENERATION_ARCHITECTURES:
        item = f'    "{name}",\n'
        if item not in text:
            marker = '    "Qwen3OmniMoeForConditionalGeneration",\n'
            text = text.replace(marker, item + marker)
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sglang-root",
        required=True,
        type=Path,
        help="Path to site-packages/sglang",
    )
    args = parser.parse_args()

    models_dir = args.sglang_root / "srt" / "models"
    target_module = models_dir / "qwen3_5_attn_res.py"
    shutil.copyfile(SOURCE, target_module)
    print(f"copied {SOURCE} -> {target_module}")

    qwen_vl = args.sglang_root / "srt" / "multimodal" / "processors" / "qwen_vl.py"
    if qwen_vl.exists():
        text = qwen_vl.read_text(encoding="utf-8")
        text = add_import_names(text, "from sglang.srt.models.qwen3_omni_moe import")
        text = add_model_list_names(text)
        qwen_vl.write_text(text, encoding="utf-8")
        print(f"patched {qwen_vl}")

    model_config = args.sglang_root / "srt" / "configs" / "model_config.py"
    if model_config.exists():
        text = model_config.read_text(encoding="utf-8")
        text = add_arch_list_names(text)
        model_config.write_text(text, encoding="utf-8")
        print(f"patched {model_config}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
