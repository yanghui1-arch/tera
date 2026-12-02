#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "${1:-}" == "infer" ]]; then
  shift
  exec "${TERA_PYTHON:-python}" -B -u -m tera.infer "$@"
fi
exec "${TERA_PYTHON:-python}" -u -m tera.train "$@"
