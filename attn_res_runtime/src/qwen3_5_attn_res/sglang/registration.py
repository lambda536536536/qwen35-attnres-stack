"""SGLang runtime registration helpers."""

from __future__ import annotations


EXTERNAL_MODEL_PACKAGE = "qwen3_5_attn_res.sglang"


def register_sglang_attn_res_models(overwrite: bool = True) -> None:
    """Register this package with SGLang's model registry at runtime."""

    from sglang.srt.models.registry import ModelRegistry

    ModelRegistry.register(EXTERNAL_MODEL_PACKAGE, overwrite=overwrite)

