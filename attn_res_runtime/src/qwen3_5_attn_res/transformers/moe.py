"""Transformers Qwen3.5 MoE Attention Residuals models."""

from __future__ import annotations

import torch
from torch import nn

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeDecoderLayer,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeModelOutputWithPast,
    Qwen3_5MoeTextModel,
)

from qwen3_5_attn_res.common import AttnResOperator, resolve_block_config
from qwen3_5_attn_res.transformers.dense import _prepare_position_ids

# Transformers 5.6 checks custom MoE model files for this marker before
# enabling dynamic expert implementations. The actual expert layer is inherited
# from the upstream Qwen3.5-MoE module.
# @use_experts_implementation


class Qwen3_5MoeAttnResTextModel(Qwen3_5MoeTextModel):
    """Qwen3.5-MoE text model with model-level BLOCK Attention Residuals."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.attn_res_ops = nn.ModuleList(
            [AttnResOperator(config.hidden_size) for _ in range(config.num_hidden_layers)]
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        position_ids, text_position_ids = _prepare_position_ids(
            inputs_embeds, past_key_values, position_ids
        )

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )
        linear_attn_mask = self._update_linear_attn_mask(
            attention_mask, past_key_values
        )

        hidden_states = inputs_embeds
        embed = hidden_states
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        block_config = resolve_block_config(self.config)
        blocks: list[torch.Tensor] = []
        partial_block: torch.Tensor | None = None

        for layer_idx, decoder_layer in enumerate(
            self.layers[: block_config.num_layers]
        ):
            layer_mask = (
                linear_attn_mask
                if self.config.layer_types[layer_idx] == "linear_attention"
                else causal_mask
            )

            source_list = list(blocks)
            if partial_block is not None:
                source_list.append(partial_block)

            if len(source_list) == 0:
                h_l = hidden_states
            else:
                sources = torch.stack(source_list, dim=0)
                h_l = embed + self.attn_res_ops[layer_idx](sources)

            hidden_states = decoder_layer(
                h_l,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

            delta = hidden_states - h_l
            partial_block = delta if partial_block is None else partial_block + delta

            if (
                (layer_idx + 1) % block_config.block_size == 0
                and partial_block is not None
            ):
                blocks.append(partial_block)
                partial_block = None

        hidden_states = self.norm(hidden_states)
        return Qwen3_5MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class Qwen3_5MoeAttnResForCausalLM(Qwen3_5MoeForCausalLM):
    """Text-only Qwen3.5-MoE with model-level Attention Residuals."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.model = Qwen3_5MoeAttnResTextModel(config)


class Qwen3_5MoeAttnResForConditionalGeneration(
    Qwen3_5MoeForConditionalGeneration
):
    """Multimodal Qwen3.5-MoE with model-level Attention Residuals."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.model.language_model = Qwen3_5MoeAttnResTextModel(config.text_config)


class Qwen3_5MoeAttnResNestedDecoderLayer(Qwen3_5MoeDecoderLayer):
    """Qwen3.5-MoE decoder layer with nested AttnRes aggregation."""

    def __init__(self, config, layer_idx) -> None:
        super().__init__(config, layer_idx)
        self.attn_res = AttnResOperator(config.hidden_size)
        self._last_state_before: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        embed: torch.Tensor | None = None,
        sources: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.FloatTensor:
        if embed is not None and sources is not None:
            h_l = embed + self.attn_res(sources)
            self._last_state_before = h_l
            return super().forward(
                h_l,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )

        self._last_state_before = hidden_states
        return super().forward(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )


class Qwen3_5MoeAttnResNestedTextModel(Qwen3_5MoeTextModel):
    """Qwen3.5-MoE text model with nested BLOCK Attention Residuals."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.layers = nn.ModuleList(
            [
                Qwen3_5MoeAttnResNestedDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        position_ids, text_position_ids = _prepare_position_ids(
            inputs_embeds, past_key_values, position_ids
        )

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )
        linear_attn_mask = self._update_linear_attn_mask(
            attention_mask, past_key_values
        )

        hidden_states = inputs_embeds
        embed = hidden_states
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        block_config = resolve_block_config(self.config)
        blocks: list[torch.Tensor] = []
        partial_block: torch.Tensor | None = None

        for layer_idx, decoder_layer in enumerate(
            self.layers[: block_config.num_layers]
        ):
            layer_mask = (
                linear_attn_mask
                if self.config.layer_types[layer_idx] == "linear_attention"
                else causal_mask
            )

            source_list = list(blocks)
            if partial_block is not None:
                source_list.append(partial_block)

            if len(source_list) == 0:
                hidden_states = decoder_layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=layer_mask,
                    position_ids=text_position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    **kwargs,
                )
            else:
                sources = torch.stack(source_list, dim=0)
                hidden_states = decoder_layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=layer_mask,
                    position_ids=text_position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    embed=embed,
                    sources=sources,
                    **kwargs,
                )

            state_before = decoder_layer._last_state_before
            delta = hidden_states - state_before
            partial_block = delta if partial_block is None else partial_block + delta

            if (
                (layer_idx + 1) % block_config.block_size == 0
                and partial_block is not None
            ):
                blocks.append(partial_block)
                partial_block = None

        hidden_states = self.norm(hidden_states)
        return Qwen3_5MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class Qwen3_5MoeAttnResNestedForCausalLM(Qwen3_5MoeForCausalLM):
    """Text-only Qwen3.5-MoE with nested Attention Residuals."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.model = Qwen3_5MoeAttnResNestedTextModel(config)


class Qwen3_5MoeAttnResNestedForConditionalGeneration(
    Qwen3_5MoeForConditionalGeneration
):
    """Multimodal Qwen3.5-MoE with nested Attention Residuals."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.model.language_model = Qwen3_5MoeAttnResNestedTextModel(
            config.text_config
        )


__all__ = [
    "Qwen3_5MoeAttnResForCausalLM",
    "Qwen3_5MoeAttnResForConditionalGeneration",
    "Qwen3_5MoeAttnResNestedForCausalLM",
    "Qwen3_5MoeAttnResNestedForConditionalGeneration",
    "Qwen3_5MoeAttnResNestedDecoderLayer",
    "Qwen3_5MoeAttnResNestedTextModel",
    "Qwen3_5MoeAttnResTextModel",
]
