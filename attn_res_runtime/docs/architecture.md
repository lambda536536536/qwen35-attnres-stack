# Architecture

## Shared Concept

Attention Residuals replace fixed additive residual accumulation with a
learnable depth-wise attention over historical representation deltas.

The project keeps the mathematical operator shared and isolates framework
integration details in adapters.

## Repository Layers

The repository has five active layers:

1. `src/`: maintained source code for shared logic and framework adapters.
2. `scripts/`: operational entry points for checking environments, applying
   package patches, and running smoke tests.
3. `configs/`: model config fragments for Dense and MoE AttnRes model copies.
4. `tests/`: unit, framework static, integration, and Transformers forward
   checks.
5. `logs/`: resumable progress notes and validation results.

The current vLLM and SGLang integrations require framework package glue
outside the model class. That glue is applied through scripts and generated
from maintained source under `src/`, rather than edited manually in
`site-packages`.

## Common Layer

`src/qwen3_5_attn_res/common/`

- `operator.py`: framework-neutral PyTorch `AttnResOperator`.
- `config.py`: helpers for reading `attn_res_n_blocks`.
- `naming.py`: architecture name constants.

The operator preserves zero-init equivalence by computing:

```python
weights = softmax(logits, dim=0) * n_sources
out = einsum(weights, sources)
```

When `pseudo_query` is zero, the output equals `sources.sum(dim=0)`.

## Transformers Adapter

`src/qwen3_5_attn_res/transformers/`

- `dense.py`: Qwen3.5 Dense Parallel and Nested classes.
- `moe.py`: Qwen3.5 MoE Parallel and Nested classes.
- `registration.py`: registration helper for Transformers Auto classes.

The Transformers adapter is the local reference path for operator behavior and
forward-equivalence tests.

## vLLM Adapter

`src/qwen3_5_attn_res/vllm/`

- `qwen3_5_attn_res.py`: vLLM Dense and MoE, Parallel and Nested model
  classes.
- `registration.py`: runtime registration helper for in-process validation.

The validation venv uses `scripts/apply_vllm_patch.py` to copy the model module
into `vllm.model_executor.models` and patch vLLM's model registry.

vLLM compatibility details validated against `vllm==0.19.0`:

- model registry resolves all eight AttnRes architecture names;
- missing `attn_res_ops.*.pseudo_query` parameters are marked as loaded;
- `make_layers` factories use the current `prefix` keyword;
- runtime smoke uses `enforce_eager=True`;
- MoE FP8 TP=2 load/generate works on the local FP8 checkpoint.

## SGLang Adapter

`src/qwen3_5_attn_res/sglang/`

- `qwen3_5_attn_res.py`: SGLang Dense and MoE, Parallel and Nested model
  classes.
- `registration.py`: runtime registration helper for SGLang model registry
  discovery.

The validation venv uses `scripts/apply_sglang_patch.py` to:

- copy the model module into `sglang.srt.models`;
- patch Qwen VL multimodal processor recognition for AttnRes
  ConditionalGeneration classes;
- patch model config multimodal architecture lists.

SGLang compatibility details validated against `sglang==0.5.9`:

- ConditionalGeneration AttnRes classes resolve through `ModelRegistry`;
- ConditionalGeneration weight loading remaps
  `model.language_model.visual.*` to `visual.*` for SGLang's multimodal class
  layout;
- nested layer factories use the current `prefix` keyword;
- nested decoder layer constructors match the current base signatures;
- layer range lookup handles both `start_layer/end_layer` and
  `_start_layer/_end_layer`;
- nested linear and attention layers follow their framework-specific forward
  signatures;
- nested forward uses the full residual stream as each layer input, matching
  the vLLM AttnRes semantics;
- nested layers clone captured `state_before` values so SGLang fused
  add-rmsnorm cannot mutate the tensors used for AttnRes delta computation;
- Dense BF16 TP=1 and MoE FP8 TP=2 load/generate work on the local
  checkpoints.

## Parallel Variant

The model owns `attn_res_ops`, one operator per decoder layer.

Block bookkeeping lives in model forward:

```text
embed = original input state
blocks = completed block deltas
partial_block = current running block delta
sources = blocks + partial_block
h_l = embed + AttnRes(sources)
delta = layer(h_l) - h_l
```

## Nested Variant

Each decoder layer owns one `attn_res` operator.

The model forward still owns block bookkeeping, but aggregation happens inside
the decoder layer after receiving `embed` and `sources`. Attention layers and
linear-attention layers keep separate call conventions because the SGLang base
classes expose different `forward` signatures.

For SGLang specifically, the nested adapter must not keep `_last_state_before`
as a direct reference to the tensor passed into the base layer. SGLang's CUDA
fused `GemmaRMSNorm` path can update residual tensors in-place, so the adapter
stores a cloned layer-pre state before calling the base layer. Without this,
`delta = state_after - state_before` can use a mutated state and corrupt the
AttnRes source blocks, which manifests as garbled generation.

## Config Strategy

Model config copies set the desired architecture name and the AttnRes block
count:

```json
{
  "architectures": ["<AttnRes architecture name>"],
  "text_config": {
    "attn_res_n_blocks": 4
  }
}
```

For text-only CausalLM configs, `attn_res_n_blocks` can live at the root if the
framework flattens text config.

Available config fragments:

```text
configs/dense/
├── parallel_conditional_generation.json
├── nested_conditional_generation.json
├── parallel_causal_lm.json
└── nested_causal_lm.json

configs/moe/
├── parallel_conditional_generation.json
├── nested_conditional_generation.json
├── parallel_causal_lm.json
└── nested_causal_lm.json
```

## Validation Scope

Runtime GPU smoke has validated the architectures present in the local
checkpoints:

- `Qwen3_5AttnResNestedForConditionalGeneration`
- `Qwen3_5MoeAttnResForConditionalGeneration`

Static tests cover the broader architecture-name and artifact matrix. Additional
runtime checkpoints are still needed to exercise Parallel Dense and Nested MoE
as real model loads.
