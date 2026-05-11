"""Optional Transformers registration helpers."""

from __future__ import annotations

from typing import Iterable


def _iter_model_classes() -> Iterable[type]:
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

    return (
        Qwen3_5AttnResForCausalLM,
        Qwen3_5AttnResForConditionalGeneration,
        Qwen3_5AttnResNestedForCausalLM,
        Qwen3_5AttnResNestedForConditionalGeneration,
        Qwen3_5MoeAttnResForCausalLM,
        Qwen3_5MoeAttnResForConditionalGeneration,
        Qwen3_5MoeAttnResNestedForCausalLM,
        Qwen3_5MoeAttnResNestedForConditionalGeneration,
    )


def attach_to_transformers_namespace() -> tuple[type, ...]:
    """Attach AttnRes classes to the runtime Transformers module namespace.

    This makes direct imports such as ``from transformers import
    Qwen3_5AttnResForCausalLM`` work in the current Python process after this
    function is called. It does not edit installed package files.
    """

    import transformers
    import transformers.models.qwen3_5.modeling_qwen3_5 as dense_modeling
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as moe_modeling

    classes = tuple(_iter_model_classes())
    for cls in classes:
        setattr(transformers, cls.__name__, cls)
        target = moe_modeling if "Moe" in cls.__name__ else dense_modeling
        setattr(target, cls.__name__, cls)
    return classes


def register_attn_res_auto_models() -> None:
    """Register AttnRes classes with Transformers AutoModel mappings.

    This is a runtime registration helper. It preserves the original Qwen3.5
    model classes as defaults while allowing `config.architectures` to select
    AttnRes class names through Transformers' `_get_model_class` logic.
    """

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5TextConfig,
    )
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
        Qwen3_5MoeTextConfig,
    )
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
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

    attach_to_transformers_namespace()

    AutoModelForCausalLM.register(
        Qwen3_5TextConfig,
        (
            Qwen3_5ForCausalLM,
            Qwen3_5AttnResForCausalLM,
            Qwen3_5AttnResNestedForCausalLM,
        ),
        exist_ok=True,
    )
    AutoModelForCausalLM.register(
        Qwen3_5MoeTextConfig,
        (
            Qwen3_5MoeForCausalLM,
            Qwen3_5MoeAttnResForCausalLM,
            Qwen3_5MoeAttnResNestedForCausalLM,
        ),
        exist_ok=True,
    )
    AutoModelForImageTextToText.register(
        Qwen3_5Config,
        (
            Qwen3_5ForConditionalGeneration,
            Qwen3_5AttnResForConditionalGeneration,
            Qwen3_5AttnResNestedForConditionalGeneration,
        ),
        exist_ok=True,
    )
    AutoModelForImageTextToText.register(
        Qwen3_5MoeConfig,
        (
            Qwen3_5MoeForConditionalGeneration,
            Qwen3_5MoeAttnResForConditionalGeneration,
            Qwen3_5MoeAttnResNestedForConditionalGeneration,
        ),
        exist_ok=True,
    )

