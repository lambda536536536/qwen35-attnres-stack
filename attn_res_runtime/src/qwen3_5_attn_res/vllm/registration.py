"""vLLM runtime registration helpers."""

from __future__ import annotations

from qwen3_5_attn_res.common.naming import (
    ALL_ARCHITECTURES,
    DENSE_NESTED_CAUSAL_LM,
    DENSE_NESTED_CONDITIONAL_GENERATION,
    DENSE_PARALLEL_CAUSAL_LM,
    DENSE_PARALLEL_CONDITIONAL_GENERATION,
    MOE_NESTED_CAUSAL_LM,
    MOE_NESTED_CONDITIONAL_GENERATION,
    MOE_PARALLEL_CAUSAL_LM,
    MOE_PARALLEL_CONDITIONAL_GENERATION,
)


VLLM_MODEL_MODULE = "qwen3_5_attn_res.vllm.qwen3_5_attn_res"

VLLM_ARCHITECTURE_REGISTRY = {
    DENSE_PARALLEL_CAUSAL_LM: f"{VLLM_MODEL_MODULE}:Qwen3_5AttnResForCausalLM",
    DENSE_NESTED_CAUSAL_LM: f"{VLLM_MODEL_MODULE}:Qwen3_5AttnResNestedForCausalLM",
    DENSE_PARALLEL_CONDITIONAL_GENERATION: (
        f"{VLLM_MODEL_MODULE}:Qwen3_5AttnResForConditionalGeneration"
    ),
    DENSE_NESTED_CONDITIONAL_GENERATION: (
        f"{VLLM_MODEL_MODULE}:Qwen3_5AttnResNestedForConditionalGeneration"
    ),
    MOE_PARALLEL_CAUSAL_LM: f"{VLLM_MODEL_MODULE}:Qwen3_5MoeAttnResForCausalLM",
    MOE_NESTED_CAUSAL_LM: f"{VLLM_MODEL_MODULE}:Qwen3_5MoeAttnResNestedForCausalLM",
    MOE_PARALLEL_CONDITIONAL_GENERATION: (
        f"{VLLM_MODEL_MODULE}:Qwen3_5MoeAttnResForConditionalGeneration"
    ),
    MOE_NESTED_CONDITIONAL_GENERATION: (
        f"{VLLM_MODEL_MODULE}:Qwen3_5MoeAttnResNestedForConditionalGeneration"
    ),
}


def register_vllm_attn_res_models() -> None:
    """Register AttnRes architecture names with vLLM's ModelRegistry.

    This is a runtime alternative to patching vLLM's built-in registry. It must
    run in the same Python process before vLLM resolves the model architecture.
    """

    from vllm.model_executor.models.registry import ModelRegistry

    for arch in ALL_ARCHITECTURES:
        ModelRegistry.register_model(arch, VLLM_ARCHITECTURE_REGISTRY[arch])


def registry_patch_lines() -> list[str]:
    """Return text lines for a manual vLLM registry patch."""

    return [
        f'    "{arch}": ("qwen3_5_attn_res.vllm.qwen3_5_attn_res", "{target.split(":")[-1]}"),'
        for arch, target in VLLM_ARCHITECTURE_REGISTRY.items()
    ]

