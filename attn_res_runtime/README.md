# qwen3_5-attn-res

Integrated Qwen3.5 Attention Residuals project for Transformers, vLLM, and
SGLang.

The repository rebuilds the existing AttnRes work in one place, with shared
core logic and separate framework adapters. The framework package edits are
repeatable through scripts, so validation environments can be recreated without
manual long-lived changes inside `.venv/site-packages`.

## Current Status

- Shared AttnRes operator and config helpers are implemented.
- Transformers Dense and MoE adapters are implemented with unit and forward
  equivalence tests.
- vLLM Dense and MoE adapters are implemented and patched into `.venv-vllm`.
- SGLang Dense and MoE adapters are implemented and patched into `.venv-sglang`.
- SGLang nested AttnRes includes the fused add-rmsnorm safety fix: captured
  layer-pre states are cloned before SGLang can mutate residual tensors
  in-place.
- Runtime GPU smoke tests passed for:
  - vLLM Dense Nested ConditionalGeneration.
  - vLLM MoE FP8 ConditionalGeneration.
  - SGLang Dense Nested ConditionalGeneration.
  - SGLang MoE FP8 ConditionalGeneration.
- Latest progress details are recorded in `logs/progress.md`.

## Project Layout

```text
qwen3_5-attn-res/
├── README.md
├── pyproject.toml
├── configs/
│   ├── dense/
│   └── moe/
├── docs/
│   ├── architecture.md
│   ├── migration-notes.md
│   └── testing.md
├── logs/
│   └── progress.md
├── scripts/
│   ├── apply_transformers_patch.py
│   ├── apply_vllm_patch.py
│   ├── apply_sglang_patch.py
│   ├── check_env.py
│   ├── run_transformers_smoke.py
│   ├── run_vllm_smoke.py
│   └── run_sglang_smoke.py
├── src/
│   └── qwen3_5_attn_res/
│       ├── common/
│       ├── transformers/
│       ├── vllm/
│       └── sglang/
└── tests/
    ├── integration/
    ├── sglang/
    ├── transformers/
    ├── unit/
    └── vllm/
```

## Implementation Boundaries

- `src/qwen3_5_attn_res/common/`: shared AttnRes operator and config helpers.
- `src/qwen3_5_attn_res/transformers/`: Transformers model classes and
  registration helpers.
- `src/qwen3_5_attn_res/vllm/`: vLLM model classes and runtime registration
  helper.
- `src/qwen3_5_attn_res/sglang/`: SGLang model classes and runtime registration
  helper.
- `scripts/`: repeatable environment checks, patch application, and smoke
  tests.
- `configs/`: sample `config.json` fragments for Dense and MoE AttnRes model
  copies.
- `tests/`: unit tests, framework static checks, and Transformers forward
  checks.

The current vLLM and SGLang validation flow intentionally patches installed
framework packages through `scripts/apply_vllm_patch.py` and
`scripts/apply_sglang_patch.py`. The maintained source still lives under
`src/`; the package patch is a repeatable deployment step for the target venv.

## Architecture Matrix

Implemented class coverage:

| Framework | Dense CausalLM | Dense ConditionalGeneration | MoE CausalLM | MoE ConditionalGeneration |
| --- | --- | --- | --- | --- |
| Transformers | Parallel + Nested | Parallel + Nested | Parallel + Nested | Parallel + Nested |
| vLLM | Parallel + Nested | Parallel + Nested | Parallel + Nested | Parallel + Nested |
| SGLang | Parallel + Nested | Parallel + Nested | Parallel + Nested | Parallel + Nested |

Runtime validation completed on local checkpoints:

| Framework | Checkpoint | Architecture | TP | Quantization | Result |
| --- | --- | --- | --- | --- | --- |
| vLLM | `/data/cyx/weights/Qwen3.5-2B-AttnRes` | `Qwen3_5AttnResNestedForConditionalGeneration` | 1 | BF16 | Passed |
| vLLM | `/data/cyx/weights/Qwen3.5-35B-A3B-FP8-AttnRes` | `Qwen3_5MoeAttnResForConditionalGeneration` | 2 | FP8 | Passed |
| SGLang | `/data/cyx/weights/Qwen3.5-2B-AttnRes` | `Qwen3_5AttnResNestedForConditionalGeneration` | 1 | BF16 | Passed |
| SGLang | `/data/cyx/weights/Qwen3.5-35B-A3B-FP8-AttnRes` | `Qwen3_5MoeAttnResForConditionalGeneration` | 2 | FP8 | Passed |

## Core AttnRes Rule

The shared operator must satisfy:

```python
out = AttnResOperator(sources)
```

When `pseudo_query == 0`, output must equal:

```python
sources.sum(dim=0)
```

This is achieved by scaling source softmax weights by `N_src`.

## Validated Environments

vLLM validation environment:

```text
.venv-vllm
vllm==0.19.0
transformers==4.57.6
torch==2.10.0
flashinfer-python==0.6.6
```

SGLang validation environment:

```text
.venv-sglang
sglang==0.5.9
transformers==4.57.1
torch==2.9.1
flashinfer-python==0.6.3
```

SGLang runtime tests used:

```text
FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer
SGLANG_DISABLE_CUDNN_CHECK=1
```

The CuDNN check was disabled because the current SGLang venv has Torch
2.9.1+cu128 with CuDNN 9.10. For production-like validation, install a CuDNN
version compatible with the SGLang runtime path instead of relying on the
disable flag.

## Patch And Smoke Commands

Apply vLLM package patch:

```bash
.venv-vllm/bin/python scripts/apply_vllm_patch.py \
  --vllm-models-dir .venv-vllm/lib/python3.12/site-packages/vllm/model_executor/models
```

Run vLLM Dense smoke:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/python scripts/run_vllm_smoke.py \
  --model-path /data/cyx/weights/Qwen3.5-2B-AttnRes \
  --tp 1 \
  --gpu-memory-utilization 0.3 \
  --max-model-len 8192 \
  --max-tokens 8 \
  --prompt Hello
```

Run vLLM MoE FP8 smoke:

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

Apply SGLang package patch:

```bash
XDG_CACHE_HOME=/tmp/qwen3_5_attn_res_cache \
FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer \
.venv-sglang/bin/python scripts/apply_sglang_patch.py \
  --sglang-root .venv-sglang/lib/python3.12/site-packages/sglang
```

Run SGLang Dense smoke:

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

Use `--sampling-backend pytorch` when debugging SGLang generation to separate
model-forward issues from FlashInfer sampling behavior.

Run SGLang MoE FP8 smoke:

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

## Local Tests

Run lightweight checks:

```bash
python -m py_compile scripts/run_vllm_smoke.py scripts/run_sglang_smoke.py \
  src/qwen3_5_attn_res/vllm/qwen3_5_attn_res.py \
  src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py

pytest tests/vllm/test_vllm_static.py \
  tests/sglang/test_sglang_static.py \
  tests/integration/test_project_artifacts.py
```

The latest lightweight check result was `6 passed`.
