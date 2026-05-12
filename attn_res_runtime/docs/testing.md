# Testing

Testing progresses from framework-independent behavior to package patch checks
and finally GPU smoke tests. The smoke scripts accept explicit model paths and
resource limits so they can run against copied checkpoints without changing the
source repository.

## Unit And Static Tests

Unit tests cover:

- `AttnResOperator` zero-init equivalence for `[N, B, T, D]` and
  `[N, tokens, D]` shapes.
- `attn_res_n_blocks` parsing and block-size fallback.
- Architecture name constants for Dense/MoE, Parallel/Nested, and
  CausalLM/ConditionalGeneration combinations.

Framework static tests cover:

- vLLM architecture names and model source artifacts.
- SGLang architecture names and package patch artifacts.
- Config fragments and script presence.

Latest lightweight validation:

```bash
pytest tests/vllm/test_vllm_static.py \
  tests/sglang/test_sglang_static.py \
  tests/integration/test_project_artifacts.py
```

Result:

```text
6 passed
```

## Transformers Tests

The Transformers adapter has local tests for registration and forward
equivalence. Run:

```bash
pytest tests/unit tests/transformers
```

The full test suite previously passed with `25 passed` before GPU runtime smoke
validation was added.

## Runtime Environments

Validated vLLM environment:

```text
.venv-vllm
vllm==0.19.0
transformers==4.57.6
torch==2.10.0
flashinfer-python==0.6.6
```

Validated SGLang environment:

```text
.venv-sglang
sglang==0.5.9
transformers==4.57.1
torch==2.9.1
flashinfer-python==0.6.3
```

The runtime smoke tests were executed outside the default sandbox so CUDA was
visible. The machine had two NVIDIA GeForce RTX 4090 GPUs.

## Package Patch Checks

Apply and check vLLM patch:

```bash
.venv-vllm/bin/python scripts/apply_vllm_patch.py \
  --vllm-models-dir .venv-vllm/lib/python3.12/site-packages/vllm/model_executor/models

.venv-vllm/bin/python -m py_compile \
  src/qwen3_5_attn_res/vllm/qwen3_5_attn_res.py \
  .venv-vllm/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5_attn_res.py
```

Apply and check SGLang patch:

```bash
XDG_CACHE_HOME=/tmp/qwen3_5_attn_res_cache \
FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer \
.venv-sglang/bin/python scripts/apply_sglang_patch.py \
  --sglang-root .venv-sglang/lib/python3.12/site-packages/sglang

.venv-sglang/bin/python -m py_compile \
  src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py \
  .venv-sglang/lib/python3.12/site-packages/sglang/srt/models/qwen3_5_attn_res.py
```

## vLLM Smoke Tests

The vLLM smoke script does not mutate `config.json` by default. If
`--architecture` differs from the checkpoint config, use `--patch-config` or
create a copied model config directory first.

Dense Nested ConditionalGeneration:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/python scripts/run_vllm_smoke.py \
  --model-path /data/cyx/weights/Qwen3.5-2B-AttnRes \
  --tp 1 \
  --gpu-memory-utilization 0.3 \
  --max-model-len 8192 \
  --max-tokens 8 \
  --prompt Hello
```

Validated result:

```text
architecture: Qwen3_5AttnResNestedForConditionalGeneration
generated 8 tokens successfully
```

MoE FP8 ConditionalGeneration:

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv-vllm/bin/python scripts/run_vllm_smoke.py \
  --model-path /data/cyx/weights/Qwen3.5-35B-A3B-FP8-AttnRes \
  --tp 2 \
  --quantization fp8 \
  --gpu-memory-utilization 0.65 \
  --max-model-len 4096 \
  --max-tokens 8 \
  --prompt Hello
```

Validated result:

```text
architecture: Qwen3_5MoeAttnResForConditionalGeneration
generated 8 tokens successfully
```

## SGLang Smoke Tests

SGLang smoke tests need a writable FlashInfer workspace. The script sets
`SGLANG_EXTERNAL_MODEL_PACKAGE=qwen3_5_attn_res.sglang` internally. The current
venv also needs `SGLANG_DISABLE_CUDNN_CHECK=1` because CuDNN 9.10 is below the
version recommended by SGLang for this path.

Dense Nested ConditionalGeneration:

```bash
CUDA_VISIBLE_DEVICES=0 \
FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer \
SGLANG_DISABLE_CUDNN_CHECK=1 \
.venv-sglang/bin/python scripts/run_sglang_smoke.py \
  --model-path /data/cyx/weights/Qwen3.5-2B-AttnRes \
  --tp 1 \
  --mem-fraction-static 0.3 \
  --context-length 4096 \
  --max-new-tokens 8 \
  --prompt Hello
```

For SGLang generation debugging, add `--sampling-backend pytorch` to rule out
FlashInfer sampling when checking whether a failure comes from model forward or
sampling.

To prove the SGLang worker process is executing AttnRes, set
`QWEN35_ATTNRES_PROBE_JSONL=/tmp/qwen3_5_attnres_sglang_calls.jsonl` before
creating the engine. The shared operator appends one JSONL record per
`AttnResOperator.forward` call when this variable is set; the probe is disabled
by default and must not be enabled for throughput measurements.

Validated result:

```text
architecture: Qwen3_5AttnResNestedForConditionalGeneration
weights loaded, KV/Mamba cache allocated, generated 8 tokens
```

MoE FP8 ConditionalGeneration:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer \
SGLANG_DISABLE_CUDNN_CHECK=1 \
.venv-sglang/bin/python scripts/run_sglang_smoke.py \
  --model-path /data/cyx/weights/Qwen3.5-35B-A3B-FP8-AttnRes \
  --tp 2 \
  --quantization fp8 \
  --mem-fraction-static 0.65 \
  --context-length 4096 \
  --max-new-tokens 8 \
  --prompt Hello
```

Validated result:

```text
architecture: Qwen3_5MoeAttnResForConditionalGeneration
weights loaded, KV/Mamba cache allocated, generated 8 tokens
```

## Remaining Coverage

- Runtime smoke tests have validated one Dense Nested checkpoint and one MoE
  FP8 checkpoint for vLLM and SGLang. Parallel Dense and Nested MoE should be
  tested when matching checkpoint configs are available.
- Long-context, multi-request, streaming, and server API launch tests are not
  covered by the current smoke scripts.
- SGLang should be retested without `SGLANG_DISABLE_CUDNN_CHECK=1` after the
  venv uses a compatible CuDNN package.
