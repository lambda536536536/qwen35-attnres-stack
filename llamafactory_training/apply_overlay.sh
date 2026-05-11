#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /path/to/LLaMA-Factory" >&2
  exit 1
fi

TARGET_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERLAY_DIR="${SCRIPT_DIR}/overlay"

if [[ ! -d "${TARGET_DIR}" ]]; then
  echo "target directory does not exist: ${TARGET_DIR}" >&2
  exit 1
fi

cp -a "${OVERLAY_DIR}/." "${TARGET_DIR}/"
echo "overlay applied to ${TARGET_DIR}"
