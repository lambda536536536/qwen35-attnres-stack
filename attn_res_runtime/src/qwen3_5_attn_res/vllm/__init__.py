"""vLLM integration."""

from .registration import (
    VLLM_ARCHITECTURE_REGISTRY,
    register_vllm_attn_res_models,
)

__all__ = [
    "VLLM_ARCHITECTURE_REGISTRY",
    "register_vllm_attn_res_models",
]

