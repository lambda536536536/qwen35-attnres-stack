from __future__ import annotations

import pytest

pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")


def test_transformers_attn_res_classes_are_importable() -> None:
    from qwen3_5_attn_res.common import naming
    from qwen3_5_attn_res.transformers.dense import (
        Qwen3_5AttnResForCausalLM,
        Qwen3_5AttnResForConditionalGeneration,
        Qwen3_5AttnResNestedForCausalLM,
        Qwen3_5AttnResNestedForConditionalGeneration,
    )
    from qwen3_5_attn_res.transformers.moe import (
        Qwen3_5MoeAttnResForCausalLM,
        Qwen3_5MoeAttnResForConditionalGeneration,
        Qwen3_5MoeAttnResNestedForCausalLM,
        Qwen3_5MoeAttnResNestedForConditionalGeneration,
    )

    classes = (
        Qwen3_5AttnResForCausalLM,
        Qwen3_5AttnResForConditionalGeneration,
        Qwen3_5AttnResNestedForCausalLM,
        Qwen3_5AttnResNestedForConditionalGeneration,
        Qwen3_5MoeAttnResForCausalLM,
        Qwen3_5MoeAttnResForConditionalGeneration,
        Qwen3_5MoeAttnResNestedForCausalLM,
        Qwen3_5MoeAttnResNestedForConditionalGeneration,
    )

    assert {cls.__name__ for cls in classes} == set(naming.ALL_ARCHITECTURES)


def test_attach_to_transformers_namespace() -> None:
    import transformers
    from qwen3_5_attn_res.transformers.dense import Qwen3_5AttnResForCausalLM
    from qwen3_5_attn_res.transformers.registration import (
        attach_to_transformers_namespace,
    )

    classes = attach_to_transformers_namespace()

    assert len(classes) == 8
    assert transformers.Qwen3_5AttnResForCausalLM is Qwen3_5AttnResForCausalLM


def test_auto_model_registration_selects_architectures() -> None:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.auto.auto_factory import _get_model_class
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5TextConfig,
    )
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
        Qwen3_5MoeTextConfig,
    )
    from qwen3_5_attn_res.transformers.dense import (
        Qwen3_5AttnResForCausalLM,
        Qwen3_5AttnResForConditionalGeneration,
        Qwen3_5AttnResNestedForCausalLM,
        Qwen3_5AttnResNestedForConditionalGeneration,
    )
    from qwen3_5_attn_res.transformers.moe import (
        Qwen3_5MoeAttnResForCausalLM,
        Qwen3_5MoeAttnResForConditionalGeneration,
        Qwen3_5MoeAttnResNestedForCausalLM,
        Qwen3_5MoeAttnResNestedForConditionalGeneration,
    )
    from qwen3_5_attn_res.transformers.registration import (
        register_attn_res_auto_models,
    )

    register_attn_res_auto_models()

    cases = (
        (
            Qwen3_5TextConfig(architectures=["Qwen3_5AttnResForCausalLM"]),
            AutoModelForCausalLM._model_mapping,
            Qwen3_5AttnResForCausalLM,
        ),
        (
            Qwen3_5TextConfig(architectures=["Qwen3_5AttnResNestedForCausalLM"]),
            AutoModelForCausalLM._model_mapping,
            Qwen3_5AttnResNestedForCausalLM,
        ),
        (
            Qwen3_5MoeTextConfig(architectures=["Qwen3_5MoeAttnResForCausalLM"]),
            AutoModelForCausalLM._model_mapping,
            Qwen3_5MoeAttnResForCausalLM,
        ),
        (
            Qwen3_5MoeTextConfig(
                architectures=["Qwen3_5MoeAttnResNestedForCausalLM"]
            ),
            AutoModelForCausalLM._model_mapping,
            Qwen3_5MoeAttnResNestedForCausalLM,
        ),
        (
            Qwen3_5Config(
                architectures=["Qwen3_5AttnResForConditionalGeneration"]
            ),
            AutoModelForImageTextToText._model_mapping,
            Qwen3_5AttnResForConditionalGeneration,
        ),
        (
            Qwen3_5Config(
                architectures=["Qwen3_5AttnResNestedForConditionalGeneration"]
            ),
            AutoModelForImageTextToText._model_mapping,
            Qwen3_5AttnResNestedForConditionalGeneration,
        ),
        (
            Qwen3_5MoeConfig(
                architectures=["Qwen3_5MoeAttnResForConditionalGeneration"]
            ),
            AutoModelForImageTextToText._model_mapping,
            Qwen3_5MoeAttnResForConditionalGeneration,
        ),
        (
            Qwen3_5MoeConfig(
                architectures=["Qwen3_5MoeAttnResNestedForConditionalGeneration"]
            ),
            AutoModelForImageTextToText._model_mapping,
            Qwen3_5MoeAttnResNestedForConditionalGeneration,
        ),
    )

    for config, mapping, expected in cases:
        assert _get_model_class(config, mapping) is expected

