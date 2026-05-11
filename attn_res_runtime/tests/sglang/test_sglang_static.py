from __future__ import annotations

import ast
from pathlib import Path

from qwen3_5_attn_res.common import naming
from qwen3_5_attn_res.sglang.registration import EXTERNAL_MODEL_PACKAGE


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "qwen3_5_attn_res" / "sglang" / "qwen3_5_attn_res.py"


def class_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def test_sglang_source_defines_all_architecture_classes() -> None:
    names = class_names(SOURCE)
    assert set(naming.ALL_ARCHITECTURES).issubset(names)
    assert "EntryClass" in SOURCE.read_text(encoding="utf-8")


def test_sglang_external_package_name() -> None:
    assert EXTERNAL_MODEL_PACKAGE == "qwen3_5_attn_res.sglang"

