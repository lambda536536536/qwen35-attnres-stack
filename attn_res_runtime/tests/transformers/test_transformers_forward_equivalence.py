from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")


def test_dense_text_models_are_zero_init_equivalent_to_base() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from qwen3_5_attn_res.transformers.dense import (
        Qwen3_5AttnResNestedTextModel,
        Qwen3_5AttnResTextModel,
    )

    config = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attn_res_n_blocks=2,
        use_cache=False,
    )

    base = Qwen3_5TextModel(config).eval()
    parallel = Qwen3_5AttnResTextModel(config).eval()
    nested = Qwen3_5AttnResNestedTextModel(config).eval()
    parallel.load_state_dict(base.state_dict(), strict=False)
    nested.load_state_dict(base.state_dict(), strict=False)

    input_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = base(input_ids=input_ids, use_cache=False).last_hidden_state
        parallel_out = parallel(input_ids=input_ids, use_cache=False).last_hidden_state
        nested_out = nested(input_ids=input_ids, use_cache=False).last_hidden_state

    torch.testing.assert_close(parallel_out, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(nested_out, expected, rtol=1e-5, atol=1e-6)


def test_moe_text_models_are_zero_init_equivalent_to_base() -> None:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeTextConfig,
    )
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeTextModel,
    )
    from qwen3_5_attn_res.transformers.moe import (
        Qwen3_5MoeAttnResNestedTextModel,
        Qwen3_5MoeAttnResTextModel,
    )

    config = Qwen3_5MoeTextConfig(
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention", "full_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attn_res_n_blocks=2,
        use_cache=False,
        experts_implementation="eager",
    )

    base = Qwen3_5MoeTextModel(config).eval()
    parallel = Qwen3_5MoeAttnResTextModel(config).eval()
    nested = Qwen3_5MoeAttnResNestedTextModel(config).eval()
    parallel.load_state_dict(base.state_dict(), strict=False)
    nested.load_state_dict(base.state_dict(), strict=False)

    input_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = base(input_ids=input_ids, use_cache=False).last_hidden_state
        parallel_out = parallel(input_ids=input_ids, use_cache=False).last_hidden_state
        nested_out = nested(input_ids=input_ids, use_cache=False).last_hidden_state

    torch.testing.assert_close(parallel_out, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(nested_out, expected, rtol=1e-5, atol=1e-6)

