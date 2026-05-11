from __future__ import annotations

from types import SimpleNamespace

import pytest

from qwen3_5_attn_res.common.config import (
    get_attn_res_n_blocks,
    get_num_hidden_layers,
    get_text_config,
    resolve_block_config,
)


def test_resolve_block_config_from_nested_dict() -> None:
    cfg = {
        "text_config": {
            "num_hidden_layers": 24,
            "attn_res_n_blocks": 4,
        }
    }

    resolved = resolve_block_config(cfg)

    assert resolved.num_layers == 24
    assert resolved.n_blocks == 4
    assert resolved.block_size == 6


def test_resolve_block_config_from_object_config() -> None:
    cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            num_hidden_layers=40,
            attn_res_n_blocks=4,
        )
    )

    resolved = resolve_block_config(cfg)

    assert resolved.num_layers == 40
    assert resolved.n_blocks == 4
    assert resolved.block_size == 10


def test_missing_n_blocks_defaults_to_one_block_per_layer() -> None:
    cfg = {"text_config": {"num_hidden_layers": 24}}

    resolved = resolve_block_config(cfg)

    assert resolved.n_blocks == 24
    assert resolved.block_size == 1


def test_invalid_n_blocks_falls_back_to_one_block_per_layer() -> None:
    cfg = {
        "text_config": {
            "num_hidden_layers": 24,
            "attn_res_n_blocks": 5,
        }
    }

    resolved = resolve_block_config(cfg)

    assert resolved.n_blocks == 24
    assert resolved.block_size == 1


def test_flattened_config_is_supported() -> None:
    cfg = {"num_hidden_layers": 24, "attn_res_n_blocks": 1}

    assert get_text_config(cfg) is cfg
    assert get_num_hidden_layers(cfg) == 24
    assert get_attn_res_n_blocks(cfg) == 1

    resolved = resolve_block_config(cfg)
    assert resolved.n_blocks == 1
    assert resolved.block_size == 24


def test_num_hidden_layers_is_required() -> None:
    with pytest.raises(ValueError, match="num_hidden_layers"):
        resolve_block_config({})

