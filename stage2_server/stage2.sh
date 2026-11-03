#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${STAGE2_PYTHON:-/var/tmp/sjstewart-nlp-stage2/venv/bin/python}"
export TRITON_PTXAS_BLACKWELL_PATH="${TRITON_PTXAS_BLACKWELL_PATH:-/usr/local/cuda/bin/ptxas}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Runtime missing. Recreate the isolated runtime before resuming." >&2
  exit 1
fi
if [[ "${1:-status}" == start || "${1:-status}" == resume || "${1:-status}" == stop ]]; then
  "$PYTHON_BIN" "$HERE/plots/watch_plots.py" "${1/resume/start}" \
    --run-dir /home/sjstewart/NLP-PROJECT12-hyojin/results/stage2_server_v1
fi
exec "$PYTHON_BIN" "$HERE/manage_stage2.py" "${1:-status}" --config "$HERE/config.json"
