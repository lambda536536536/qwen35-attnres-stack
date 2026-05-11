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

Then choose the relevant area:

- `attn_res_runtime/` for `transformers`, `vllm`, `sglang`
- `llamafactory_training/` for LLaMA-Factory training-path work

## Runtime Work

The AttnRes runtime package is already organized in:

- `/data/ly/codex/qwen35-attnres-stack/attn_res_runtime/src/qwen3_5_attn_res`

Important entry points:

- `transformers/registration.py`
- `vllm/registration.py`
- `sglang/registration.py`

Validation helpers:

- `scripts/check_env.py`
- `scripts/run_transformers_smoke.py`
- `scripts/run_vllm_smoke.py`
- `scripts/run_sglang_smoke.py`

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

## Environment Constraints

- Keep runtime envs and source trees separate.
- Avoid large blind dependency installs if the target env is already prepared.
- If `peft` expects `HybridCache` but the installed `transformers` does not
  provide it, inspect:
  `/data/ly/codex/qwen35-attnres-stack/llamafactory_training/patches/peft_hybridcache_compat.patch`

## Expected Local Paths From The Original Validation

- AttnRes source: `/data/ly/codex/qwen3_5-attn-res`
- LLaMA-Factory copy: `/data/ly/codex/LLaMA-Factory-attnres`
- venv: `/data/ly/codex/venvs/llamafactory-attnres`
- model checkpoint: `/data/cyx/weights/Qwen3.5-2B-AttnRes`

Treat these as defaults, not requirements. Update commands and YAMLs if the
target environment uses different paths.

## Working Style

- Prefer reusing the collected code over reconstructing it from notes.
- Before changing anything, identify whether the task is runtime-only,
  LLaMA-Factory-only, or both.
- When validating, use the smallest smoke path first, then broader tests or
  training runs.
