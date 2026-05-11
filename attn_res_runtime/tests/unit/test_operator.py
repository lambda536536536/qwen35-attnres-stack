from __future__ import annotations

import pytest
import torch

from qwen3_5_attn_res.common import AttnResOperator


def test_zero_init_equivalence_for_batch_sequence_shape() -> None:
    op = AttnResOperator(hidden_size=16)
    sources = torch.randn(4, 2, 3, 16)

    out = op(sources)

    assert out.shape == (2, 3, 16)
    torch.testing.assert_close(out, sources.sum(dim=0), rtol=1e-6, atol=1e-6)


def test_zero_init_equivalence_for_flattened_token_shape() -> None:
    op = AttnResOperator(hidden_size=8)
    sources = torch.randn(3, 5, 8)

    out = op(sources)

    assert out.shape == (5, 8)
    torch.testing.assert_close(out, sources.sum(dim=0), rtol=1e-6, atol=1e-6)


def test_operator_accepts_single_source() -> None:
    op = AttnResOperator(hidden_size=8)
    sources = torch.randn(1, 5, 8)

    out = op(sources)

    torch.testing.assert_close(out, sources[0], rtol=1e-6, atol=1e-6)


def test_operator_rejects_wrong_hidden_size() -> None:
    op = AttnResOperator(hidden_size=8)
    sources = torch.randn(2, 5, 7)

    with pytest.raises(ValueError, match="hidden_size=8"):
        op(sources)


def test_operator_rejects_invalid_constructor_args() -> None:
    with pytest.raises(ValueError, match="hidden_size"):
        AttnResOperator(hidden_size=0)
    with pytest.raises(ValueError, match="eps"):
        AttnResOperator(hidden_size=8, eps=0)

