#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/ly/codex/LLaMA-Factory-attnres
CLI=/data/ly/codex/venvs/llamafactory-attnres/bin/llamafactory-cli
LOG_DIR="$ROOT/experiments/attnres_block_sweep/logs"

mkdir -p "$LOG_DIR"
cd "$ROOT"

export PYTHONPATH=/data/ly/codex/qwen3_5-attn-res/src
export PYTHONPYCACHEPREFIX=/tmp/qwen3_5_attnres_pycache
export XDG_CACHE_HOME=/tmp/qwen3_5_attn_res_cache
export TOKENIZERS_PARALLELISM=false
export DISABLE_VERSION_CHECK=1

BLOCKS=${BLOCKS:-"1 8 12 24"}

for n_blocks in $BLOCKS; do
  yaml="examples/train_lora/attnres_block_sweep/kunlun_self_cognition_attnres_nblocks_${n_blocks}.yaml"
  log="$LOG_DIR/train_nblocks_${n_blocks}.log"
  echo "[attnres-block-sweep] start nblocks=${n_blocks} log=${log}"
  "$CLI" train "$yaml" >"$log" 2>&1
  echo "[attnres-block-sweep] done nblocks=${n_blocks}"
done
