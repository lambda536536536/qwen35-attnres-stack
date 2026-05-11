"""Shared AttnRes components."""

from .config import AttnResBlockConfig, resolve_block_config
from .operator import AttnResOperator

__all__ = [
    "AttnResBlockConfig",
    "AttnResOperator",
    "resolve_block_config",
]

