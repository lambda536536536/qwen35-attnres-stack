# Migration Notes

Reference sources:

- `/data/cyx/new_project/vllm/QWEN3_5_ATTN_RES_GUIDE.md`
- `/data/cyx/new_project/vllm/qwen3_5_attn_res.py`
- `/data/cyx/new_project/vllm/transformers_qwen3_5_attn_res.py`
- `/data/cyx/new_project/vllm/transformers_qwen3_5_moe_attn_res.py`
- `/data/ly/projects/sglang-qwen3_5_attnres/`

## Preserved Rules

- `AttnResOperator` zero init equals standard residual summation.
- Source attention uses `weights = softmax(logits, dim=0) * N_src`.
- Operator einsum uses ellipsis-compatible shapes so flattened token batches
  work.
- Missing `pseudo_query` weights are marked as loaded in strict loaders.
- vLLM smoke uses eager execution until dynamic block bookkeeping is known to be
  compile-safe.
- MoE integrations preserve framework-specific expert weight mapping and FP8
  scale loading.

## Source vs Package Patch Strategy

Reusable implementation code lives under `src/qwen3_5_attn_res/`.

Installed framework package files are modified only through repeatable scripts:

- `scripts/apply_transformers_patch.py`
- `scripts/apply_vllm_patch.py`
- `scripts/apply_sglang_patch.py`

This differs from the original reference workflow, which relied on direct edits
inside framework package directories. The project still supports package
patching because vLLM and SGLang need registry or multimodal glue, but the
source of truth remains in this repository.

## vLLM Migration Notes

Validated target:

```text
vllm==0.19.0
transformers==4.57.6
torch==2.10.0
flashinfer-python==0.6.6
```

Implemented package patch behavior:

- copy `src/qwen3_5_attn_res/vllm/qwen3_5_attn_res.py` to
  `vllm/model_executor/models/qwen3_5_attn_res.py`;
- add all eight Dense/MoE, Parallel/Nested, CausalLM/ConditionalGeneration
  architecture names to vLLM registry;
- keep runtime registration available for in-process tests through
  `qwen3_5_attn_res.vllm.registration`.

Compatibility fixes made during validation:

- vLLM 0.19.0 `make_layers` calls nested factories with `prefix`, not
  `layer_prefix`;
- smoke script now avoids mutating checkpoint `config.json` by default;
- MoE smoke should rely on the patched registry rather than runtime
  re-registration for the validated flow.

Runtime validated:

- Dense Nested ConditionalGeneration, TP=1, BF16.
- MoE ConditionalGeneration, TP=2, FP8.

## SGLang Migration Notes

Validated target:

```text
sglang==0.5.9
transformers==4.57.1
torch==2.9.1
flashinfer-python==0.6.3
```

Implemented package patch behavior:

- copy `src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py` to
  `sglang/srt/models/qwen3_5_attn_res.py`;
- patch `sglang/srt/multimodal/processors/qwen_vl.py` so Qwen VL processor
  lookup recognizes AttnRes ConditionalGeneration classes;
- patch `sglang/srt/configs/model_config.py` so multimodal architecture lists
  include AttnRes ConditionalGeneration classes;
- keep runtime registration available through
  `qwen3_5_attn_res.sglang.registration`.

Compatibility fixes made during validation:

- CausalLM wrappers normalize root ConditionalGeneration configs to
  `text_config` before constructing SGLang text layers;
- ConditionalGeneration loaders remap `model.language_model.visual.*` weights
  to SGLang's expected `visual.*` names;
- nested factory accepts `prefix`;
- nested decoder layer constructors match the SGLang 0.5.9 base signatures;
- layer range lookup supports both `start_layer/end_layer` and
  `_start_layer/_end_layer`;
- nested linear layer forward argument order follows the local SGLang call
  convention;
- nested source branch distinguishes attention layers by class instead of
  checking for a `self_attn` attribute.
- nested forward feeds the full residual stream into each layer with
  `residual=None`, matching the vLLM AttnRes path;
- nested decoder layers clone `_last_state_before` before calling SGLang base
  layers, because fused add-rmsnorm can mutate residual tensors in-place and
  otherwise corrupt AttnRes delta computation.

Runtime validated:

- Dense Nested ConditionalGeneration, TP=1, BF16.
- MoE ConditionalGeneration, TP=2, FP8.

Runtime notes:

- set `FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer`;
- current SGLang venv needs `SGLANG_DISABLE_CUDNN_CHECK=1` because its CuDNN
  version is below SGLang's recommended threshold for this path;
- for `python -m sglang.launch_server` workflows, set
  `SGLANG_EXTERNAL_MODEL_PACKAGE=qwen3_5_attn_res.sglang`.

## Remaining Migration Work

- Add or generate static patch files under `patches/` if this project needs to
  distribute framework diffs without running Python patch scripts.
- Validate Parallel Dense and Nested MoE with matching checkpoint configs.
- Validate API server launch paths, not only in-process `LLM` and `Engine`
  smoke scripts.
- Retest SGLang without disabling the CuDNN check after upgrading the venv's
  CuDNN package.
