#!/usr/bin/env bash
# Stage 1d: test-set probes (Macro-F1/UAR, CCC/Pearson) for every layer and representation vs. lexical baseline
# -> results/stage1/<dataset>/probe_results.json, probe_table.csv, test_predictions.csv. CPU only.
# Env: DATASETS="esconv emotwics"  BOOTSTRAP=1000  JOBS=6 (parallel layer workers x OMP_NUM_THREADS=4 threads)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS="${DATASETS:-esconv emotwics}"; BOOTSTRAP="${BOOTSTRAP:-1000}"
log "probes $DATASETS"
python stage1_probes.py --datasets $DATASETS --bootstrap "$BOOTSTRAP" --jobs "${JOBS:-6}" 2>&1 | tee "$LOG_DIR"/stage1_probes.log
