"""vLLM Qwen3.5 Attention Residuals integration.

This module is designed as an external vLLM model module. It expects a target
vLLM version that already provides `vllm.model_executor.models.qwen3_5`.
Use `qwen3_5_attn_res.vllm.registration.register_vllm_attn_res_models()` before
creating an LLM object, or apply a generated registry patch for server usage.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice

import numpy as np
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import GemmaRMSNorm as Qwen3_5RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLMBase,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeProcessingInfo,
    Qwen3_5ProcessingInfo,
)
from vllm.model_executor.models.qwen3_next import QwenNextMixtureOfExperts
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5Config
from vllm.transformers_utils.configs.qwen3_5_moe import Qwen3_5MoeConfig

from qwen3_5_attn_res.common import AttnResOperator, resolve_block_config


class _Qwen3_5AttnResHybridMixin:
    """Hybrid and M-RoPE hooks required by vLLM V1 for CausalLM classes."""

    is_hybrid = True
    supports_mrope = True

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def get_mrope_input_positions(self, input_tokens, mm_features):
        text_len = len(input_tokens)
        llm_positions = np.broadcast_to(np.arange(text_len), (3, text_len)).copy()
        return torch.from_numpy(llm_positions), 0


def _mark_attn_res_loaded(model: nn.Module, loaded: set[str], marker: str) -> set[str]:
    for name, _ in model.named_parameters():
        if marker in name and "pseudo_query" in name:
            loaded.add(name)
    return loaded


def _remap_conditional_generation_prefix(weights):
    for name, tensor in weights:
        if name.startswith("model.language_model."):
            name = "model." + name[len("model.language_model.") :]
        yield name, tensor


class Qwen3_5AttnResModel(Qwen3_5Model):
    """Qwen3.5 text model with model-level BLOCK Attention Residuals."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        block_config = resolve_block_config(config)
        self.n_blocks = block_config.n_blocks
        self.block_size = block_config.block_size
        self.attn_res_ops = nn.ModuleList(
            [AttnResOperator(config.hidden_size) for _ in range(block_config.num_layers)]
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        embed = hidden_states if residual is None else hidden_states + residual
        blocks: list[torch.Tensor] = []
        partial_block: torch.Tensor | None = None
        aux_hidden_states: list[torch.Tensor] = []

        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            state_before = hidden_states + residual if residual is not None else hidden_states
            source_list = list(blocks)
            if partial_block is not None:
                source_list.append(partial_block)

            if len(source_list) == 0:
                h_l = state_before
            else:
                h_l = embed + self.attn_res_ops[layer_idx](torch.stack(source_list, dim=0))

            if layer_idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(h_l)

            hidden_states, residual = layer(
                hidden_states=h_l,
                residual=None,
                positions=positions,
            )
            state_after = hidden_states + residual
            delta = state_after - h_l
            partial_block = delta if partial_block is None else partial_block + delta

            if (layer_idx + 1) % self.block_size == 0 and partial_block is not None:
                blocks.append(partial_block)
                partial_block = None

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})

        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class Qwen3_5AttnResForCausalLM(
    _Qwen3_5AttnResHybridMixin, Qwen3_5ForCausalLMBase
):
    """Text-only Qwen3.5 with model-level Attention Residuals."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(list(_remap_conditional_generation_prefix(weights)))
        return _mark_attn_res_loaded(self, loaded, "attn_res_ops")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        scheduler_config = vllm_config.scheduler_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3.5 currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.quant_config = vllm_config.quant_config

        nn.Module.__init__(self)
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = Qwen3_5AttnResModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if vllm_config.lora_config:
            base = getattr(Qwen3_5ForCausalLMBase, "packed_modules_mapping", {})
            self.packed_modules_mapping = {k: list(v) for k, v in base.items()}
            self.packed_modules_mapping.pop("in_proj_qkvz", None)
            self.packed_modules_mapping["in_proj_qkv"] = ["in_proj_qkv"]
            self.packed_modules_mapping["in_proj_z"] = ["in_proj_z"]

        if get_pp_group().is_last_rank:
            self.lm_head = (
                self.model.embed_tokens
                if config.tie_word_embeddings
                else ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
            )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5AttnResForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Multimodal Qwen3.5 with model-level Attention Residuals."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        return _mark_attn_res_loaded(self, loaded, "attn_res_ops")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        self.update_packed_mapping(enable_lora=vllm_config.lora_config is not None)
        config: Qwen3_5Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = False

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5AttnResForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )


class Qwen3_5AttnResNestedDecoderLayer(Qwen3_5DecoderLayer):
    """Qwen3.5 decoder layer with nested AttnRes aggregation."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__(vllm_config=vllm_config, layer_type=layer_type, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        self.attn_res = AttnResOperator(config.hidden_size)
        self._last_state_before: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        embed: torch.Tensor | None = None,
        sources: torch.Tensor | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if embed is not None and sources is not None:
            h_l = embed + self.attn_res(sources)
            self._last_state_before = h_l
            return super().forward(h_l, residual=None, positions=positions, **kwargs)

        self._last_state_before = (
            hidden_states if residual is None else hidden_states + residual
        )
        return super().forward(
            hidden_states, residual=residual, positions=positions, **kwargs
        )


class Qwen3_5AttnResNestedModel(Qwen3_5Model):
    """Qwen3.5 text model with nested BLOCK Attention Residuals."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        block_config = resolve_block_config(config)

        self.config = config
        self.enable_lora = vllm_config.lora_config is not None
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)

        def get_layer(prefix: str):
            return Qwen3_5AttnResNestedDecoderLayer(
                vllm_config=vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            block_config.num_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self.norm = (
            Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if get_pp_group().is_last_rank
            else PPMissingLayer()
        )
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.num_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.do_not_compile = True
        self.n_blocks = block_config.n_blocks
        self.block_size = block_config.block_size

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        embed = hidden_states if residual is None else hidden_states + residual
        blocks: list[torch.Tensor] = []
        partial_block: torch.Tensor | None = None
        aux_hidden_states: list[torch.Tensor] = []

        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            state_before = hidden_states + residual if residual is not None else hidden_states
            source_list = list(blocks)
            if partial_block is not None:
                source_list.append(partial_block)

            if len(source_list) == 0:
                hidden_states, residual = layer(
                    hidden_states=state_before,
                    residual=None,
                    positions=positions,
                )
            else:
                hidden_states, residual = layer(
                    hidden_states=state_before,
                    residual=None,
                    positions=positions,
                    embed=embed,
                    sources=torch.stack(source_list, dim=0),
                )

            if layer_idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(state_before)

            if isinstance(layer, Qwen3_5AttnResNestedDecoderLayer):
                state_before = layer._last_state_before
            state_after = hidden_states + residual
            delta = state_after - state_before
            partial_block = delta if partial_block is None else partial_block + delta

            if (layer_idx + 1) % self.block_size == 0 and partial_block is not None:
                blocks.append(partial_block)
                partial_block = None

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})

        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class Qwen3_5AttnResNestedForCausalLM(
    _Qwen3_5AttnResHybridMixin, Qwen3_5ForCausalLMBase
):
    """Text-only Qwen3.5 with nested Attention Residuals."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(list(_remap_conditional_generation_prefix(weights)))
        return _mark_attn_res_loaded(self, loaded, "attn_res")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        scheduler_config = vllm_config.scheduler_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3.5 currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.quant_config = vllm_config.quant_config

        nn.Module.__init__(self)
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = Qwen3_5AttnResNestedModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if vllm_config.lora_config:
            base = getattr(Qwen3_5ForCausalLMBase, "packed_modules_mapping", {})
            self.packed_modules_mapping = {k: list(v) for k, v in base.items()}
            self.packed_modules_mapping.pop("in_proj_qkvz", None)
            self.packed_modules_mapping["in_proj_qkv"] = ["in_proj_qkv"]
            self.packed_modules_mapping["in_proj_z"] = ["in_proj_z"]

        if get_pp_group().is_last_rank:
            self.lm_head = (
                self.model.embed_tokens
                if config.tie_word_embeddings
                else ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
            )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5AttnResNestedForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Multimodal Qwen3.5 with nested Attention Residuals."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        return _mark_attn_res_loaded(self, loaded, "attn_res")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        self.update_packed_mapping(enable_lora=vllm_config.lora_config is not None)
        config: Qwen3_5Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = False

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5AttnResNestedForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )


class Qwen3_5MoeAttnResForCausalLM(
    Qwen3_5AttnResForCausalLM, QwenNextMixtureOfExperts
):
    """MoE Qwen3.5 with model-level Attention Residuals."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.set_moe_parameters()


class Qwen3_5MoeAttnResNestedForCausalLM(
    Qwen3_5AttnResNestedForCausalLM, QwenNextMixtureOfExperts
):
    """MoE Qwen3.5 with nested Attention Residuals."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.set_moe_parameters()


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5MoeAttnResForConditionalGeneration(Qwen3_5MoeForConditionalGeneration):
    """Multimodal MoE Qwen3.5 with model-level Attention Residuals."""

    is_3d_moe_weight: bool = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        return _mark_attn_res_loaded(self, loaded, "attn_res_ops")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        self.update_packed_mapping(enable_lora=vllm_config.lora_config is not None)
        config: Qwen3_5MoeConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = False

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5MoeAttnResForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5MoeAttnResNestedForConditionalGeneration(
    Qwen3_5MoeForConditionalGeneration
):
    """Multimodal MoE Qwen3.5 with nested Attention Residuals."""

    is_3d_moe_weight: bool = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        return _mark_attn_res_loaded(self, loaded, "attn_res")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        self.update_packed_mapping(enable_lora=vllm_config.lora_config is not None)
        config: Qwen3_5MoeConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = False

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5MoeAttnResNestedForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()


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
