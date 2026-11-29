#!/usr/bin/env bash
# Stage 2a: steered generation on ESConv -> results/stage2/<split>/generations.jsonl (resumable).
# Usage: SPLIT=validation scripts/stage2_generate.sh   (alpha sweep, 20 conversations)
#        SPLIT=test       scripts/stage2_generate.sh   (frozen alphas from frozen_config.json, 100 conversations)
# Env: N  ALPHAS="-2 -1 1 2"  STEER_UNIT=sd|active_mean  CONDITIONS (default all)  RANDOM_SETS=5  LAYER (default: steering_layer)
#      BATCH=8  MAX_NEW_TOKENS=80  GPU=1  DEVICE  DTYPE  MODEL_DIR  SAE_DIR
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SPLIT="${SPLIT:-validation}"; ALPHAS="${ALPHAS:--2 -1 1 2}"; RANDOM_SETS="${RANDOM_SETS:-5}"; BATCH="${BATCH:-8}"; MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-80}"
[[ "$SPLIT" == test && ! -f "${EMOTION_STAGE2_ROOT:-${EMOTION_RESULTS:-results}/stage2}/frozen_config.json" ]] && { echo "Run the validation stage first (frozen_config.json missing)" >&2; exit 1; }
extra=(--unit "${STEER_UNIT:-sd}"); [[ -n "${N:-}" ]] && extra+=(--n "$N"); [[ -n "${LAYER:-}" ]] && extra+=(--layer "$LAYER"); [[ -n "${CONDITIONS:-}" ]] && extra+=(--conditions $CONDITIONS)
use_gpu; gemma_args
log "generate $SPLIT"
python stage2_generate.py --split "$SPLIT" --alphas $ALPHAS --random-sets "$RANDOM_SETS" --batch-size "$BATCH" --max-new-tokens "$MAX_NEW_TOKENS" "${extra[@]}" "${GEMMA_ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/stage2_generate_${SPLIT}.log"
