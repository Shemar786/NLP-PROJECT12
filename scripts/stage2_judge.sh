#!/usr/bin/env bash
# Stage 2b: local LLM judge (pointwise rubric + blind pairwise vs. no intervention) -> results/stage2/<split>/judgments_*.jsonl
# Env: SPLIT=validation|test  JUDGE_MODEL=Qwen/Qwen2.5-7B-Instruct  JUDGE_DTYPE=bfloat16  BATCH=16  PAIRWISE=1  GPU=1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SPLIT="${SPLIT:-validation}"; JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"; BATCH="${BATCH:-16}"
extra=(); [[ "${PAIRWISE:-1}" == 0 ]] && extra+=(--no-pairwise)
use_gpu
log "judge $SPLIT with $JUDGE_MODEL"
python stage2_judge.py --split "$SPLIT" --judge-model "$JUDGE_MODEL" --device "$DEVICE" --dtype "${JUDGE_DTYPE:-bfloat16}" --batch-size "$BATCH" "${extra[@]}" 2>&1 | tee -a "$LOG_DIR/stage2_judge_${SPLIT}.log"
