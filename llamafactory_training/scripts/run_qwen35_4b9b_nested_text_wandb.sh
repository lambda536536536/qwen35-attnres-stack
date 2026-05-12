#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/ly/codex/LLaMA-Factory-attnres
VENV=/data/ly/codex/venvs/llamafactory-attnres
PY="$VENV/bin/python"
CLI="$VENV/bin/llamafactory-cli"
EXP_ROOT="$ROOT/experiments/qwen35_4b9b_nested_text"
LOG_DIR="$EXP_ROOT/logs"

mkdir -p "$LOG_DIR"
cd "$ROOT"

export PYTHONPATH=/data/ly/codex/qwen3_5-attn-res/src:${PYTHONPATH:-}
export PYTHONPYCACHEPREFIX=/tmp/qwen35_4b9b_nested_text_pycache
export XDG_CACHE_HOME=/tmp/qwen35_4b9b_nested_text_cache
export TOKENIZERS_PARALLELISM=false
export DISABLE_VERSION_CHECK=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export WANDB_PROJECT=${WANDB_PROJECT:-qwen35-attnres-self-cognition}
export WANDB_MODE=${WANDB_MODE:-online}
export WANDB_WATCH=${WANDB_WATCH:-false}

MODELS=${MODELS:-"4b 9b"}
N_BLOCKS=${N_BLOCKS:-8}

"$PY" scripts/prepare_qwen35_4b9b_nested_text.py --n-blocks "$N_BLOCKS" --models $MODELS | tee "$LOG_DIR/prepare.log"

for size in $MODELS; do
  yaml="examples/train_lora/qwen35_4b9b_nested_text/qwen35_${size}_attnres_nested_text_self_cognition.yaml"
  log="$LOG_DIR/train_${size}.log"
  echo "[qwen35-4b9b] start size=${size} yaml=${yaml} log=${log}"
  "$CLI" train "$yaml" >"$log" 2>&1
  echo "[qwen35-4b9b] done size=${size}"
done

"$PY" scripts/evaluate_qwen35_4b9b_nested_text.py >"$LOG_DIR/evaluate.log" 2>&1
echo "[qwen35-4b9b] report written to $ROOT/reports/qwen35_4b9b_attnres_nested_text_training_report.md"
