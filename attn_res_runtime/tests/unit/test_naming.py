from __future__ import annotations

from qwen3_5_attn_res.common import naming


def test_architecture_name_matrix_has_eight_unique_entries() -> None:
    assert len(naming.ALL_ARCHITECTURES) == 8
    assert len(set(naming.ALL_ARCHITECTURES)) == 8


def test_architecture_groupings_are_complete() -> None:
    assert set(naming.DENSE_ARCHITECTURES).isdisjoint(naming.MOE_ARCHITECTURES)
    assert set(naming.PARALLEL_ARCHITECTURES).isdisjoint(naming.NESTED_ARCHITECTURES)
    assert set(naming.CAUSAL_LM_ARCHITECTURES).isdisjoint(
        naming.CONDITIONAL_GENERATION_ARCHITECTURES
    )

    assert set(naming.DENSE_ARCHITECTURES) | set(naming.MOE_ARCHITECTURES) == set(
        naming.ALL_ARCHITECTURES
    )
    assert set(naming.PARALLEL_ARCHITECTURES) | set(
        naming.NESTED_ARCHITECTURES
    ) == set(naming.ALL_ARCHITECTURES)
    assert set(naming.CAUSAL_LM_ARCHITECTURES) | set(
        naming.CONDITIONAL_GENERATION_ARCHITECTURES
    ) == set(naming.ALL_ARCHITECTURES)


def test_architecture_predicates() -> None:
    assert naming.is_attn_res_architecture(naming.DENSE_PARALLEL_CAUSAL_LM)
    assert naming.is_moe_architecture(naming.MOE_NESTED_CONDITIONAL_GENERATION)
    assert naming.is_nested_architecture(naming.DENSE_NESTED_CAUSAL_LM)
    assert naming.is_conditional_generation_architecture(
        naming.MOE_PARALLEL_CONDITIONAL_GENERATION
    )

    assert not naming.is_attn_res_architecture("Qwen3_5ForConditionalGeneration")

