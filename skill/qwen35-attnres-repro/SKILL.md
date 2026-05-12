---
name: qwen35-attnres-repro
description: Use this skill when reproducing or extending the Qwen3.5 AttnRes integration stack across transformers, vllm, sglang, or the LLaMA-Factory training path. It covers how to use the consolidated project at /data/ly/codex/qwen35-attnres-stack, where the runtime code lives, which LLaMA-Factory files must be overlaid, and how to rerun the smoke and training-path validation without rediscovering the integration work.
---

# Qwen3.5 AttnRes Reproduction

Use this skill when the task is to reproduce, inspect, or extend the collected
Qwen3.5 AttnRes integration work.

## Start Here

Read these files first:

- `/data/ly/codex/qwen35-attnres-stack/README.md`
- `/data/ly/codex/qwen35-attnres-stack/llamafactory_training/ATTNRES_LLAMAFACTORY_TRAINING_NOTES.md`
- `/data/ly/codex/qwen35-attnres-stack/llamafactory_training/ENVIRONMENT.md`

Then choose the relevant area:

- `attn_res_runtime/` for `transformers`, `vllm`, `sglang`
- `llamafactory_training/` for LLaMA-Factory training-path work
- `llamafactory_training/reports/` for the latest local validation results

## Runtime Work

The AttnRes runtime package is already organized in:

- `/data/ly/codex/qwen35-attnres-stack/attn_res_runtime/src/qwen3_5_attn_res`

Important entry points:

- `transformers/registration.py`
- `vllm/registration.py`
- `sglang/registration.py`

SGLang nested AttnRes has a known fragile point: captured layer-pre states must
be cloned before calling SGLang base layers, because fused add-rmsnorm can
mutate residual tensors in-place. If SGLang output becomes garbled, inspect
`src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py` around `_last_state_before`
and verify the clone-based fix is present.

Validation helpers:

- `scripts/check_env.py`
- `scripts/run_transformers_smoke.py`
- `scripts/run_vllm_smoke.py`
- `scripts/run_sglang_smoke.py`
- `scripts/validate_attnres_usage.py`
- `scripts/validate_sglang_attnres_runtime.py`

To prove SGLang executes AttnRes inside the worker process, set
`QWEN35_ATTNRES_PROBE_JSONL=/tmp/qwen3_5_attnres_sglang_calls.jsonl` before
creating the engine or use `scripts/validate_sglang_attnres_runtime.py`. This
probe is disabled by default and should not be used for throughput benchmarks.

Tests:

- `tests/transformers/`
- `tests/vllm/`
- `tests/sglang/`
- `tests/integration/`

When a task is backend-specific, inspect only that backend's registration,
smoke script, and tests.

## LLaMA-Factory Training Path

Do not edit the collected overlay first unless the task is to change the
integration itself.

The files to apply onto a clean LLaMA-Factory checkout are already mirrored in:

- `/data/ly/codex/qwen35-attnres-stack/llamafactory_training/overlay`

Apply them with:

```bash
/data/ly/codex/qwen35-attnres-stack/llamafactory_training/apply_overlay.sh /path/to/LLaMA-Factory
```

The core integration files are:

- `src/llamafactory/model/model_utils/qwen3_5_attn_res.py`
- `src/llamafactory/model/loader.py`
- `src/llamafactory/hparams/parser.py`
- `src/llamafactory/train/sft/workflow.py`
- `src/llamafactory/data/collator.py`

Training config and demo data are included under `overlay/examples` and
`overlay/data`.

For the self-cognition training path, use:

- `overlay/examples/train_lora/kunlun_self_cognition_attnres_pseudo_query.yaml`
- `overlay/examples/export_model/qwen3_5_attnres_self_cognition_pseudo_query.yaml`

This path uses `additional_target: attn_res` so PEFT saves the AttnRes module
and its bare `pseudo_query` parameter. Do not expect `pseudo_query` to appear as
a normal LoRA target; it is an `nn.Parameter`, not a linear module.

For block-count experiments, use:

- `scripts/prepare_attnres_block_sweep.py`
- `scripts/run_attnres_block_sweep.sh`
- `scripts/evaluate_attnres_block_sweep.py`
- `overlay/examples/train_lora/attnres_block_sweep/`

The validated block sweep only counts `attn_res_n_blocks = 1, 8, 12, 24`.
`attn_res_n_blocks` is stored in the model `config.json` /
`text_config.attn_res_n_blocks`; it is not a standard LLaMA-Factory YAML
hyperparameter.

For Qwen3.5 4B/9B nested text-only training, use:

- `scripts/prepare_qwen35_4b9b_nested_text.py`
- `scripts/run_qwen35_4b9b_nested_text_wandb.sh`
- `scripts/evaluate_qwen35_4b9b_nested_text.py`
- `scripts/compare_qwen35_4b9b_attnres_impact.py`
- `overlay/examples/train_lora/qwen35_4b9b_nested_text/`
- `experiments/qwen35_4b9b_nested_text/manifest.json`

This path converts the source Qwen3.5 4B/9B multimodal checkpoints into
text-only nested AttnRes base directories, then trains LoRA adapters directly.
Do not commit the converted base models or adapter weights.

Latest reports:

- `llamafactory_training/reports/qwen3_5_attnres_self_cognition_training_report.md`
- `llamafactory_training/reports/qwen3_5_attnres_inference_deployment_report.md`
- `llamafactory_training/reports/qwen3_5_attnres_usage_validation_report.md`
- `llamafactory_training/reports/qwen3_5_attnres_block_sweep_report.md`
- `llamafactory_training/reports/qwen35_4b9b_attnres_nested_text_training_report.md`
- `llamafactory_training/reports/qwen35_4b9b_attnres_impact_comparison.md`
- `llamafactory_training/reports/qwen35_4b9b_attnres_中文训练与影响对比报告.md`

## Environment Constraints

- Keep runtime envs and source trees separate.
- Avoid large blind dependency installs if the target env is already prepared.
- If `peft` expects `HybridCache` but the installed `transformers` does not
  provide it, inspect:
  `/data/ly/codex/qwen35-attnres-stack/llamafactory_training/patches/peft_hybridcache_compat.patch`
- The local training venv used `transformers==5.5.0`, so successful
  LLaMA-Factory commands set `DISABLE_VERSION_CHECK=1`.
- Do not commit model weights, LoRA checkpoints, datasets, virtualenvs, or API
  tokens. Reports may reference local artifact paths but should not contain
  secrets.

## Expected Local Paths From The Original Validation

- AttnRes source: `/data/ly/codex/qwen3_5-attn-res`
- LLaMA-Factory copy: `/data/ly/codex/LLaMA-Factory-attnres`
- venv: `/data/ly/codex/venvs/llamafactory-attnres`
- model checkpoint: `/data/cyx/weights/Qwen3.5-2B-AttnRes`
- Qwen3.5 4B/9B checkpoints:
  `/data/ly/weights/Qwen/Qwen3___5-4B` and
  `/data/ly/weights/Qwen/Qwen3___5-9B`
- self-cognition dataset:
  `/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl`
- final merged model from local validation:
  `/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed`

Treat these as defaults, not requirements. Update commands and YAMLs if the
target environment uses different paths.

## Working Style

- Prefer reusing the collected code over reconstructing it from notes.
- Before changing anything, identify whether the task is runtime-only,
  LLaMA-Factory-only, or both.
- When validating, use the smallest smoke path first, then broader tests or
  training runs.
