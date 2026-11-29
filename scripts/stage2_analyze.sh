#!/usr/bin/env bash
# Stage 2c: SPLIT=validation -> choose/freeze alphas (results/stage2/frozen_config.json)
#           SPLIT=test       -> paired bootstrap vs. none/random, Holm, win/tie/loss, intensity interaction. CPU only.
# Env: SPLIT  MAX_COHERENCE_DROP=0.5  BOOTSTRAP=2000  OVERWRITE_FROZEN=0
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SPLIT="${SPLIT:-validation}"
extra=(); [[ "${OVERWRITE_FROZEN:-0}" == 1 ]] && extra+=(--overwrite-frozen)
log "analyze $SPLIT"
python stage2_analyze.py --split "$SPLIT" --max-coherence-drop "${MAX_COHERENCE_DROP:-0.5}" --bootstrap "${BOOTSTRAP:-2000}" --selection-metric "${SELECTION_METRIC:-composite}" "${extra[@]}" 2>&1 | tee "$LOG_DIR/stage2_analyze_${SPLIT}.log"
