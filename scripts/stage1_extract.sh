#!/usr/bin/env bash
# Stage 1a: Gemma 2 2B residual + Gemma Scope SAE activations -> results/stage1/<dataset>/
# Env: DATASETS="esconv emotwics"  LAYERS=all (0-25; or e.g. "5 12 19")  LIMIT=0 (per stratum per split; 0 = all)
#      BATCH=16  MAX_TOKENS=128  GPU=1  DEVICE=cuda|cpu  DTYPE=float16  MODEL_DIR  SAE_DIR
# All 26 layers fit in one pass (~15 GB GPU). Layers other than 5/12/19 download the matching public Gemma Scope SAE (closest average L0 to 75).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS="${DATASETS:-esconv emotwics}"; LAYERS="${LAYERS:-all}"; LIMIT="${LIMIT:-0}"; BATCH="${BATCH:-16}"; MAX_TOKENS="${MAX_TOKENS:-128}"
[[ -f data/processed.json && -f results/splits.json ]] || "$ROOT/scripts/run_esconv.sh" baselines
[[ -f results/emotwics/processed.json ]] || "$ROOT/scripts/run_emotwics.sh"
use_gpu; gemma_args
for ds in $DATASETS; do
  log "extract $ds layers=[$LAYERS] limit=$LIMIT"
  python stage1_extract.py --dataset "$ds" --layers $LAYERS --limit "$LIMIT" --batch-size "$BATCH" --max-tokens "$MAX_TOKENS" "${GEMMA_ARGS[@]}" 2>&1 | tee "$LOG_DIR/stage1_extract_${ds}.log"
done
