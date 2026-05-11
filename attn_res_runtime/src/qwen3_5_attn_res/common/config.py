"""Shared AttnRes config helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AttnResBlockConfig:
    """Resolved block configuration for BLOCK AttnRes forwarding."""

    num_layers: int
    n_blocks: int
    block_size: int


def _read_value(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def get_text_config(config: Any) -> Any:
    """Return nested text config when present, otherwise return config itself."""

    return _read_value(config, "text_config", config)


def get_num_hidden_layers(config: Any) -> int:
    """Read ``num_hidden_layers`` from root or nested text config."""

    text_config = get_text_config(config)
    num_layers = _read_value(text_config, "num_hidden_layers")
    if num_layers is None:
        num_layers = _read_value(config, "num_hidden_layers")
    if num_layers is None:
        raise ValueError("num_hidden_layers is required")

    num_layers = int(num_layers)
    if num_layers <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {num_layers}")
    return num_layers


def get_attn_res_n_blocks(config: Any, num_layers: int | None = None) -> int:
    """Read ``attn_res_n_blocks`` with framework-compatible fallback rules."""

    resolved_num_layers = get_num_hidden_layers(config) if num_layers is None else int(num_layers)
    if resolved_num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {resolved_num_layers}")

    text_config = get_text_config(config)
    n_blocks = _read_value(text_config, "attn_res_n_blocks")
    if n_blocks is None:
        n_blocks = _read_value(config, "attn_res_n_blocks")
    if n_blocks is None or int(n_blocks) <= 0:
        return resolved_num_layers
    return int(n_blocks)


def resolve_block_config(config: Any) -> AttnResBlockConfig:
    """Resolve num layers, number of AttnRes blocks, and block size.

    If ``n_blocks`` does not evenly divide ``num_layers``, fall back to one
    block per layer. This matches the existing vLLM implementation behavior.
    """

    num_layers = get_num_hidden_layers(config)
    n_blocks = get_attn_res_n_blocks(config, num_layers=num_layers)
    block_size = num_layers // n_blocks

    if block_size * n_blocks != num_layers:
        n_blocks = num_layers
        block_size = 1

    return AttnResBlockConfig(
        num_layers=num_layers,
        n_blocks=n_blocks,
        block_size=block_size,
    )

