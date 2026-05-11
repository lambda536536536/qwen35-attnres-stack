from __future__ import annotations

import ast
from pathlib import Path

from qwen3_5_attn_res.common import naming
from qwen3_5_attn_res.vllm.registration import VLLM_ARCHITECTURE_REGISTRY


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "qwen3_5_attn_res" / "vllm" / "qwen3_5_attn_res.py"


def class_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


def test_vllm_source_defines_all_architecture_classes() -> None:
    names = class_names(SOURCE)
    assert set(naming.ALL_ARCHITECTURES).issubset(names)
    assert "EntryClass" in SOURCE.read_text(encoding="utf-8")


def test_vllm_runtime_registry_contains_all_architectures() -> None:
    assert set(VLLM_ARCHITECTURE_REGISTRY) == set(naming.ALL_ARCHITECTURES)
    for arch, target in VLLM_ARCHITECTURE_REGISTRY.items():
        module, class_name = target.split(":")
        assert module == "qwen3_5_attn_res.vllm.qwen3_5_attn_res"
        assert class_name == arch

