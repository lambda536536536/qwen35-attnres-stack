# Qwen3.5 AttnRes Stack

This repository consolidates the code and reproduction material for:

- Qwen3.5 + AttnRes runtime integration on `transformers`
- Qwen3.5 + AttnRes runtime integration on `vllm`
- Qwen3.5 + AttnRes runtime integration on `sglang`
- LLaMA-Factory training-path integration for `Qwen3.5-2B/4B/9B-AttnRes`

It was assembled from two local worktrees:

- `/data/ly/codex/qwen3_5-attn-res`
- `/data/ly/codex/LLaMA-Factory-attnres`

## Layout

```text
qwen35-attnres-stack/
├── attn_res_runtime/
│   ├── src/qwen3_5_attn_res/
│   ├── configs/
│   ├── scripts/
│   ├── tests/
│   └── docs/
├── llamafactory_training/
│   ├── overlay/
│   ├── patches/
│   ├── scripts/
│   ├── reports/
│   ├── experiments/
│   ├── apply_overlay.sh
│   ├── ATTNRES_LLAMAFACTORY_TRAINING_NOTES.md
│   ├── ENVIRONMENT.md
│   └── requirements.txt
└── skill/qwen35-attnres-repro/
    └── SKILL.md
```

## What Is Included

### `attn_res_runtime/`

This contains the AttnRes implementation and validation code relevant to:

- runtime class registration for `transformers`
- runtime model registration for `vllm`
- runtime model registration for `sglang`
- deployment smoke scripts
- static and integration tests

The SGLang adapter includes the nested AttnRes fused add-rmsnorm fix: captured
layer-pre states are cloned before SGLang can mutate residual tensors in-place.
This prevents corrupted AttnRes delta blocks and garbled generation.

Key files:

- `src/qwen3_5_attn_res/transformers/registration.py`
- `src/qwen3_5_attn_res/vllm/registration.py`
- `src/qwen3_5_attn_res/sglang/registration.py`
- `scripts/run_transformers_smoke.py`
- `scripts/run_vllm_smoke.py`
- `scripts/run_sglang_smoke.py`
- `scripts/validate_attnres_usage.py`
- `scripts/validate_sglang_attnres_runtime.py`

`AttnResOperator` also includes an opt-in runtime probe. Set
`QWEN35_ATTNRES_PROBE_JSONL=/tmp/attnres_calls.jsonl` to log one record per
operator forward call. The probe is disabled by default and should not be
enabled for throughput benchmarks.

### `llamafactory_training/`

This contains the minimum LLaMA-Factory side material needed to reproduce the
training-path integration without shipping a full extra LLaMA-Factory clone.

`overlay/` mirrors the file paths that must be overlaid onto a clean
LLaMA-Factory checkout.

Included overlay files:

- `src/llamafactory/model/model_utils/qwen3_5_attn_res.py`
- `src/llamafactory/model/loader.py`
- `src/llamafactory/hparams/parser.py`
- `src/llamafactory/train/sft/workflow.py`
- `src/llamafactory/data/collator.py`
- `examples/train_lora/qwen3_5_attn_res_lora_sft.yaml`
- `examples/train_lora/kunlun_self_cognition_attnres_pseudo_query.yaml`
- `examples/train_lora/attnres_block_sweep/*.yaml`
- `examples/train_lora/qwen35_4b9b_nested_text/*.yaml`
- `examples/export_model/qwen3_5_attnres_self_cognition_pseudo_query.yaml`
- `data/v1_sft_demo.yaml`
- `data/identity.json`
- `data/alpaca_en_demo.json`
- `data/dataset_info.json`

Supporting files:

- `apply_overlay.sh`: copies the overlay into a target LLaMA-Factory tree
- `scripts/prepare_attnres_block_sweep.py`: prepares per-block config variants
- `scripts/run_attnres_block_sweep.sh`: runs the `1/8/12/24` block sweep
- `scripts/evaluate_attnres_block_sweep.py`: summarizes metrics and ablations
- `scripts/prepare_qwen35_4b9b_nested_text.py`: converts Qwen3.5 4B/9B
  multimodal checkpoints into nested text-only AttnRes base directories and
  writes training YAMLs
- `scripts/run_qwen35_4b9b_nested_text_wandb.sh`: runs the 4B/9B nested text
  self-cognition training sequence with wandb enabled
- `scripts/evaluate_qwen35_4b9b_nested_text.py`: summarizes 4B/9B training
  metrics and compares them with prior 2B runs
- `scripts/compare_qwen35_4b9b_attnres_impact.py`: runs the zero-pseudo-query
  ablation used to compare AttnRes impact between 4B and 9B
- `reports/`: latest training, inference, AttnRes usage, and block sweep reports
- `ENVIRONMENT.md`: local venv package versions used for validation
- `patches/peft_hybridcache_compat.patch`: environment-level compatibility fix
- `ATTNRES_LLAMAFACTORY_TRAINING_NOTES.md`: run log and integration notes

### `skill/qwen35-attnres-repro/`

This skill is for other Codex agents. It tells them how to:

- inspect this repository first
- reuse the collected code instead of rediscovering it
- replay the runtime validation and LLaMA-Factory training-path integration

## Reproduction Model Paths

The original local runs used:

- AttnRes source: `/data/ly/codex/qwen3_5-attn-res`
- LLaMA-Factory copy: `/data/ly/codex/LLaMA-Factory-attnres`
- training venv: `/data/ly/codex/venvs/llamafactory-attnres`
- model checkpoint: `/data/cyx/weights/Qwen3.5-2B-AttnRes`
- Qwen3.5 4B/9B source checkpoints: `/data/ly/weights/Qwen/Qwen3___5-4B`
  and `/data/ly/weights/Qwen/Qwen3___5-9B`
- self-cognition dataset:
  `/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl`

If the target environment uses different paths, update the YAML or command
arguments accordingly.

## Quick Use

### AttnRes runtime

Work from `attn_res_runtime/`.

- install the package in editable mode in the target runtime env
- run the relevant patch helper if the backend needs patching
- run the matching smoke script or tests

### LLaMA-Factory training path

1. Prepare a clean LLaMA-Factory checkout.
2. Run:

```bash
./apply_overlay.sh /path/to/LLaMA-Factory
```

3. Apply the optional PEFT patch if the environment has the same
   `peft`/`transformers` mismatch.
4. Run the training YAML from the patched LLaMA-Factory tree.

## Notes

- This repository is a consolidation project, not a polished upstream release.
- It intentionally keeps the LLaMA-Factory side as an overlay to avoid bundling
  an entire duplicate upstream project.
- It does not include model weights, LoRA checkpoints, datasets, or virtual
  environments. Reports may reference local artifact paths from the validation
  machine.
