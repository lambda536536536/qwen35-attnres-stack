"""Transformers integration."""

from .registration import (
    attach_to_transformers_namespace,
    register_attn_res_auto_models,
)

__all__ = [
    "attach_to_transformers_namespace",
    "register_attn_res_auto_models",
]

