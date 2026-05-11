from __future__ import annotations

import json
import py_compile
from pathlib import Path

from qwen3_5_attn_res.common import naming


ROOT = Path(__file__).resolve().parents[2]


def test_config_fragments_cover_all_architectures() -> None:
    configs = sorted((ROOT / "configs").glob("*/*.json"))
    assert len(configs) == 8

    architectures = []
    for path in configs:
        data = json.loads(path.read_text(encoding="utf-8"))
        architectures.extend(data["architectures"])
        if "causal_lm" in path.name:
            assert data["attn_res_n_blocks"] == 4
        else:
            assert data["text_config"]["attn_res_n_blocks"] == 4

    assert set(architectures) == set(naming.ALL_ARCHITECTURES)


def test_scripts_are_python_syntax_valid() -> None:
    scripts = sorted((ROOT / "scripts").glob("*.py"))
    assert {path.name for path in scripts} == {
        "apply_sglang_patch.py",
        "apply_transformers_patch.py",
        "apply_vllm_patch.py",
        "check_env.py",
        "run_sglang_smoke.py",
        "run_transformers_smoke.py",
        "run_vllm_smoke.py",
    }
    for path in scripts:
        py_compile.compile(str(path), doraise=True)

