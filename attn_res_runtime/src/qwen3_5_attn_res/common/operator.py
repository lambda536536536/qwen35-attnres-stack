"""Shared Attention Residuals operator."""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnResOperator(nn.Module):
    """Depth-wise attention residual operator.

    Args:
        hidden_size: Last-dimension size of each source tensor.
        eps: Numerical stability epsilon for RMS normalization.

    Input shape is ``[N_src, ..., hidden_size]``. The prefix dimensions after
    ``N_src`` are framework-specific and may be ``[batch, seq]`` or flattened
    token dimensions.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.hidden_size = hidden_size
        self.eps = eps
        self.pseudo_query = nn.Parameter(torch.zeros(hidden_size))

    def _write_probe_record(self, sources: torch.Tensor) -> None:
        trace_path = os.environ.get("QWEN35_ATTNRES_PROBE_JSONL")
        if not trace_path:
            return

        record = {
            "pid": os.getpid(),
            "module": getattr(self, "_probe_name", None),
            "shape": list(sources.shape),
            "n_src": int(sources.shape[0]),
            "dtype": str(sources.dtype),
            "device": str(sources.device),
        }
        try:
            parent = os.path.dirname(trace_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(trace_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            # Probe logging must never affect training or inference behavior.
            return

    def _key_norm(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype)

    def forward(self, sources: torch.Tensor) -> torch.Tensor:
        """Aggregate source tensors with a learnable pseudo-query.

        Args:
            sources: Tensor shaped ``[N_src, ..., hidden_size]``.

        Returns:
            Tensor shaped ``[..., hidden_size]``.
        """
        if sources.ndim < 2:
            raise ValueError(
                "sources must have shape [N_src, ..., hidden_size], "
                f"got {tuple(sources.shape)}"
            )
        if sources.shape[0] <= 0:
            raise ValueError("sources must contain at least one source tensor")
        if sources.shape[-1] != self.hidden_size:
            raise ValueError(
                f"last dimension must be hidden_size={self.hidden_size}, "
                f"got {sources.shape[-1]}"
            )

        self._write_probe_record(sources)
        n_src = sources.shape[0]
        keys = self._key_norm(sources)
        query = self.pseudo_query.to(device=sources.device, dtype=sources.dtype)
        logits = torch.einsum("d, n ... d -> n ...", query, keys)
        weights = F.softmax(logits, dim=0) * n_src
        return torch.einsum("n ..., n ... d -> ... d", weights, sources)
