#!/usr/bin/env bash
# Stage 1b: compare candidate layers (activation frequency/magnitude separation, validation probes, seed stability)
# -> results/stage1/layer_selection.json (selected layer per dataset + steering_layer). CPU only.
# Env: DATASETS="esconv emotwics"  MAX_FVU=0.5  JOBS=6 (parallel layer workers x OMP_NUM_THREADS=4 threads)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS="${DATASETS:-esconv emotwics}"; MAX_FVU="${MAX_FVU:-0.5}"
log "select layers for $DATASETS"
python stage1_select_layers.py --datasets $DATASETS --max-fvu "$MAX_FVU" --jobs "${JOBS:-6}" 2>&1 | tee "$LOG_DIR"/stage1_select_layers.log
