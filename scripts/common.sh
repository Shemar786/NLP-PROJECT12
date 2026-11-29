#!/usr/bin/env bash
# Sourced by the other scripts: activates the conda env and moves to the repo root.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
ENV_NAME="${ENV_NAME:-nlp12}"
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo /data/hyojin/anaconda3)}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
# The Python entry points cap BLAS threads at 4 by default; override here if needed.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export HF_HOME="${HF_HOME:-$ROOT/cache/huggingface}"
# Logs follow EMOTION_RESULTS so pilot/test runs never overwrite the main logs/.
LOG_DIR="${EMOTION_STAGE2_ROOT:+$EMOTION_STAGE2_ROOT/}logs"; [[ -z "${EMOTION_STAGE2_ROOT:-}" ]] && LOG_DIR="${EMOTION_RESULTS:+$EMOTION_RESULTS/}logs"; mkdir -p logs "$LOG_DIR"
log() { echo "[$(date '+%F %T')] $*"; }

# ---- Stage 1/2 (Gemma) settings, shared by stage*.sh ----
# GPU: physical GPU index (default 1, the shared-machine test GPU); DEVICE=cpu to stay off GPUs.
# MODEL_DIR / SAE_DIR: local official files (auto-detected under weights/); DTYPE: float16 (protocol) | bfloat16 | float32.
export CPU_THREADS="${CPU_THREADS:-8}"
GPU="${GPU:-1}"; DEVICE="${DEVICE:-cuda}"; DTYPE="${DTYPE:-float16}"
MODEL_DIR="${MODEL_DIR:-}"; SAE_DIR="${SAE_DIR:-}"
[[ -z "$MODEL_DIR" && -f weights/google--gemma-2-2b/download_manifest.json ]] && MODEL_DIR=weights/google--gemma-2-2b
[[ -z "$SAE_DIR" && -f weights/google--gemma-scope-2b-pt-res/download_manifest.json ]] && SAE_DIR=weights/google--gemma-scope-2b-pt-res
gemma_args() {
  GEMMA_ARGS=(--device "$DEVICE" --dtype "$DTYPE")
  [[ -n "$MODEL_DIR" ]] && GEMMA_ARGS+=(--model-dir "$MODEL_DIR")
  [[ -n "$SAE_DIR" ]] && GEMMA_ARGS+=(--sae-dir "$SAE_DIR")
  return 0
}
use_gpu() {
  # Pins the job to $GPU and shows its current load (the machine is shared).
  [[ "$DEVICE" == cpu ]] && { export CUDA_VISIBLE_DEVICES=""; return 0; }
  export CUDA_VISIBLE_DEVICES="$GPU"
  log "GPU $GPU: $(nvidia-smi -i "$GPU" --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader)"
}
