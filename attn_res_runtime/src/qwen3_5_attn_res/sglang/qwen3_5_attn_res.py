"""SGLang Qwen3.5 Attention Residuals integration."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from sglang.srt.configs.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5TextConfig,
)
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
)
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.models.qwen3_5 import (
    ALL_DECODER_LAYER_TYPES,
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM as SGL_Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration as SGL_Qwen3_5ForConditionalGeneration,
    Qwen3_5LinearDecoderLayer,
    Qwen3_5MoeForCausalLM as SGL_Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration as SGL_Qwen3_5MoeForConditionalGeneration,
)
from sglang.srt.utils import add_prefix, make_layers

from qwen3_5_attn_res.common import AttnResOperator, resolve_block_config

logger = logging.getLogger(__name__)


def _as_text_config(config):
    return getattr(config, "text_config", config)


def _remap_conditional_generation_weights(weights):
    for name, tensor in weights:
        if name.startswith("model.language_model.visual."):
            name = "visual." + name[len("model.language_model.visual.") :]
        yield name, tensor


class _ParallelAttnResMixin:
    def _init_attn_res(self, config: Qwen3_5TextConfig) -> None:
        block_config = resolve_block_config(config)
        self.attn_res_n_blocks = block_config.n_blocks
        self.block_size = block_config.block_size
        self.attn_res_ops = nn.ModuleList(
            [AttnResOperator(config.hidden_size) for _ in range(block_config.num_layers)]
        )
        logger.info(
            "%s: n_blocks=%s, block_size=%s, num_layers=%s",
            self.__class__.__name__,
            self.attn_res_n_blocks,
            self.block_size,
            block_config.num_layers,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            hidden_states = (
                self.embed_tokens(input_ids) if input_embeds is None else input_embeds
            )
            residual = None
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            residual = pp_proxy_tensors["residual"]

        embed = hidden_states if residual is None else hidden_states + residual
        blocks: list[torch.Tensor] = []
        partial_block: torch.Tensor | None = None
        aux_hidden_states: list[torch.Tensor] = []

        start_layer = getattr(self, "start_layer", getattr(self, "_start_layer", 0))
        end_layer = getattr(
            self, "end_layer", getattr(self, "_end_layer", len(self.layers))
        )
        for layer_idx in range(start_layer, end_layer):
            layer = self.layers[layer_idx]
            source_list = list(blocks)
            if partial_block is not None:
                source_list.append(partial_block)

            state_before = hidden_states + residual if residual is not None else hidden_states
            if len(source_list) == 0:
                h_l = state_before
            else:
                h_l = embed + self.attn_res_ops[layer_idx](
                    torch.stack(source_list, dim=0)
                )

            if getattr(layer, "_is_layer_to_capture", False):
                aux_hidden_states.append(h_l)

            with get_global_expert_distribution_recorder().with_current_layer(
                layer_idx
            ):
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=h_l,
                    residual=None,
                    forward_batch=forward_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )

            state_after = hidden_states + residual
            delta = state_after - h_l
            partial_block = delta if partial_block is None else partial_block + delta

            if (layer_idx + 1) % self.block_size == 0 and partial_block is not None:
                blocks.append(partial_block)
                partial_block = None

            if (
                input_deepstack_embeds is not None
                and input_deepstack_embeds.numel() > 0
                and layer_idx < 3
            ):
                sep = self.hidden_size * layer_idx
                hidden_states.add_(
                    input_deepstack_embeds[:, sep : sep + self.hidden_size]
                )

        if not self.pp_group.is_last_rank:
            return PPProxyTensors({"hidden_states": hidden_states, "residual": residual})

        if hidden_states.shape[0] != 0:
            if residual is None:
                hidden_states = self.norm(hidden_states)
            else:
                hidden_states, _ = self.norm(hidden_states, residual)

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        loaded_params = super().load_weights(weights)
        for name, _ in self.named_parameters():
            if "attn_res_ops" in name and "pseudo_query" in name:
                loaded_params.add(name)
        return loaded_params


class Qwen3_5AttnResForCausalLM(_ParallelAttnResMixin, SGL_Qwen3_5ForCausalLM):
    """SGLang Qwen3.5 CausalLM with model-level Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        config = _as_text_config(config)
        super().__init__(config, quant_config, prefix)
        self._init_attn_res(config)


class Qwen3_5MoeAttnResForCausalLM(
    _ParallelAttnResMixin, SGL_Qwen3_5MoeForCausalLM
):
    """SGLang Qwen3.5 MoE CausalLM with model-level Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        config = _as_text_config(config)
        super().__init__(config, quant_config, prefix)
        self._init_attn_res(config)


class Qwen3_5AttnResForConditionalGeneration(SGL_Qwen3_5ForConditionalGeneration):
    """Multimodal Qwen3.5 with model-level Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5Config,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            quant_config,
            prefix,
            language_model_cls=Qwen3_5AttnResForCausalLM,
        )

    def load_weights(self, weights):
        loaded = super().load_weights(_remap_conditional_generation_weights(weights))
        for name, _ in self.named_parameters():
            if "attn_res_ops" in name and "pseudo_query" in name:
                loaded.add(name)
        return loaded


class Qwen3_5MoeAttnResForConditionalGeneration(
    SGL_Qwen3_5MoeForConditionalGeneration
):
    """Multimodal Qwen3.5 MoE with model-level Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5MoeConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            quant_config,
            prefix,
            language_model_cls=Qwen3_5MoeAttnResForCausalLM,
        )

    def load_weights(self, weights):
        loaded = super().load_weights(_remap_conditional_generation_weights(weights))
        for name, _ in self.named_parameters():
            if "attn_res_ops" in name and "pseudo_query" in name:
                loaded.add(name)
        return loaded


class Qwen3_5AttnResNestedDecoderLayer(nn.Module):
    """Marker base class for nested Qwen3.5 AttnRes layers."""


class Qwen3_5AttnResNestedAttentionDecoderLayer(
    Qwen3_5AttentionDecoderLayer, Qwen3_5AttnResNestedDecoderLayer
):
    def __init__(
        self,
        config: Qwen3_5TextConfig,
        layer_id: int,
        quant_config=None,
        prefix: str = "",
        alt_stream=None,
        is_nextn: bool = False,
    ) -> None:
        del is_nextn
        super().__init__(config, layer_id, quant_config, prefix, alt_stream)
        self.attn_res = AttnResOperator(config.hidden_size)
        self._last_state_before: torch.Tensor | None = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        embed: Optional[torch.Tensor] = None,
        sources: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if embed is not None and sources is not None:
            h_l = embed + self.attn_res(sources)
            self._last_state_before = h_l.clone()
            return super().forward(
                positions=positions,
                hidden_states=h_l,
                residual=None,
                forward_batch=forward_batch,
                **kwargs,
            )

        state_before = (
            hidden_states if residual is None else hidden_states + residual
        )
        self._last_state_before = state_before.clone()
        return super().forward(
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
            forward_batch=forward_batch,
            **kwargs,
        )


class Qwen3_5AttnResNestedLinearDecoderLayer(
    Qwen3_5LinearDecoderLayer, Qwen3_5AttnResNestedDecoderLayer
):
    def __init__(
        self,
        config: Qwen3_5TextConfig,
        layer_id: int,
        quant_config=None,
        prefix: str = "",
        alt_stream=None,
        is_nextn: bool = False,
    ) -> None:
        del is_nextn
        super().__init__(config, layer_id, quant_config, prefix, alt_stream)
        self.attn_res = AttnResOperator(config.hidden_size)
        self._last_state_before: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        embed: Optional[torch.Tensor] = None,
        sources: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if embed is not None and sources is not None:
            h_l = embed + self.attn_res(sources)
            self._last_state_before = h_l.clone()
            return super().forward(
                hidden_states=h_l,
                forward_batch=forward_batch,
                residual=None,
                **kwargs,
            )

        state_before = (
            hidden_states if residual is None else hidden_states + residual
        )
        self._last_state_before = state_before.clone()
        return super().forward(
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            residual=residual,
            **kwargs,
        )


NESTED_DECODER_LAYER_TYPES = {
    "attention": Qwen3_5AttnResNestedAttentionDecoderLayer,
    "linear_attention": Qwen3_5AttnResNestedLinearDecoderLayer,
}


class _NestedAttnResMixin:
    def _replace_with_nested_layers(self, config, quant_config, prefix: str) -> None:
        block_config = resolve_block_config(config)
        self.attn_res_n_blocks = block_config.n_blocks
        self.block_size = block_config.block_size

        def create_nested_layer(idx: int, prefix: str):
            layer_type = config.layers_block_type[idx]
            layer_class = NESTED_DECODER_LAYER_TYPES.get(
                layer_type,
                ALL_DECODER_LAYER_TYPES.get(layer_type),
            )
            if layer_type == "attention":
                prefix = add_prefix("self_attn", prefix)
            else:
                prefix = add_prefix("linear_attn", prefix)
            return layer_class(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
            )

        self.layers, self._start_layer, self._end_layer = make_layers(
            block_config.num_layers,
            create_nested_layer,
            pp_rank=self.pp_group.rank_in_group,
            pp_size=self.pp_group.world_size,
            prefix=f"{prefix}.layers",
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            hidden_states = (
                self.embed_tokens(input_ids) if input_embeds is None else input_embeds
            )
            residual = None
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            residual = pp_proxy_tensors["residual"]

        embed = hidden_states if residual is None else hidden_states + residual
        blocks: list[torch.Tensor] = []
        partial_block: torch.Tensor | None = None
        aux_hidden_states: list[torch.Tensor] = []

        start_layer = getattr(self, "start_layer", getattr(self, "_start_layer", 0))
        end_layer = getattr(
            self, "end_layer", getattr(self, "_end_layer", len(self.layers))
        )
        for layer_idx in range(start_layer, end_layer):
            layer = self.layers[layer_idx]
            state_before = (
                hidden_states + residual if residual is not None else hidden_states
            )
            source_list = list(blocks)
            if partial_block is not None:
                source_list.append(partial_block)

            if len(source_list) == 0:
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=state_before,
                    residual=None,
                    forward_batch=forward_batch,
                )
            else:
                sources = torch.stack(source_list, dim=0)
                if isinstance(layer, Qwen3_5AttnResNestedAttentionDecoderLayer):
                    hidden_states, residual = layer(
                        positions=positions,
                        hidden_states=state_before,
                        residual=None,
                        forward_batch=forward_batch,
                        embed=embed,
                        sources=sources,
                    )
                else:
                    hidden_states, residual = layer(
                        hidden_states=state_before,
                        residual=None,
                        forward_batch=forward_batch,
                        embed=embed,
                        sources=sources,
                    )

            state_before = getattr(layer, "_last_state_before", None)
            if state_before is None:
                state_before = (
                    hidden_states + residual if residual is not None else hidden_states
                )

            if getattr(layer, "_is_layer_to_capture", False):
                aux_hidden_states.append(state_before)

            state_after = (
                hidden_states + residual if residual is not None else hidden_states
            )
            delta = state_after - state_before
            partial_block = delta if partial_block is None else partial_block + delta

            if (layer_idx + 1) % self.block_size == 0 and partial_block is not None:
                blocks.append(partial_block)
                partial_block = None

            if (
                input_deepstack_embeds is not None
                and input_deepstack_embeds.numel() > 0
                and layer_idx < 3
            ):
                sep = self.hidden_size * layer_idx
                hidden_states.add_(
                    input_deepstack_embeds[:, sep : sep + self.hidden_size]
                )

        if not self.pp_group.is_last_rank:
            return PPProxyTensors({"hidden_states": hidden_states, "residual": residual})

        if hidden_states.shape[0] != 0:
            if residual is None:
                hidden_states = self.norm(hidden_states)
            else:
                hidden_states, _ = self.norm(hidden_states, residual)

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        loaded_params = super().load_weights(weights)
        for name, _ in self.named_parameters():
            if ".attn_res." in name and "pseudo_query" in name:
                loaded_params.add(name)
        return loaded_params


class Qwen3_5AttnResNestedForCausalLM(_NestedAttnResMixin, SGL_Qwen3_5ForCausalLM):
    """SGLang Qwen3.5 CausalLM with nested Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        config = _as_text_config(config)
        super().__init__(config, quant_config, prefix)
        self._replace_with_nested_layers(config, quant_config, prefix)


class Qwen3_5MoeAttnResNestedForCausalLM(
    _NestedAttnResMixin, SGL_Qwen3_5MoeForCausalLM
):
    """SGLang Qwen3.5 MoE CausalLM with nested Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        config = _as_text_config(config)
        super().__init__(config, quant_config, prefix)
        self._replace_with_nested_layers(config, quant_config, prefix)


class Qwen3_5AttnResNestedForConditionalGeneration(
    SGL_Qwen3_5ForConditionalGeneration
):
    """Multimodal Qwen3.5 with nested Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5Config,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            quant_config,
            prefix,
            language_model_cls=Qwen3_5AttnResNestedForCausalLM,
        )

    def load_weights(self, weights):
        loaded = super().load_weights(_remap_conditional_generation_weights(weights))
        for name, _ in self.named_parameters():
            if ".attn_res." in name and "pseudo_query" in name:
                loaded.add(name)
        return loaded


class Qwen3_5MoeAttnResNestedForConditionalGeneration(
    SGL_Qwen3_5MoeForConditionalGeneration
):
    """Multimodal Qwen3.5 MoE with nested Attention Residuals."""

    def __init__(
        self,
        config: Qwen3_5MoeConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            quant_config,
            prefix,
            language_model_cls=Qwen3_5MoeAttnResNestedForCausalLM,
        )

    def load_weights(self, weights):
        loaded = super().load_weights(_remap_conditional_generation_weights(weights))
        for name, _ in self.named_parameters():
            if ".attn_res." in name and "pseudo_query" in name:
                loaded.add(name)
        return loaded


EntryClass = [
    Qwen3_5AttnResForCausalLM,
    Qwen3_5AttnResForConditionalGeneration,
    Qwen3_5AttnResNestedForCausalLM,
    Qwen3_5AttnResNestedForConditionalGeneration,
    Qwen3_5MoeAttnResForCausalLM,
    Qwen3_5MoeAttnResForConditionalGeneration,
    Qwen3_5MoeAttnResNestedForCausalLM,
    Qwen3_5MoeAttnResNestedForConditionalGeneration,
]
