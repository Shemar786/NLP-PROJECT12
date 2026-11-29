#!/usr/bin/env bash
# Standalone human evaluation; final protocol users should use stage2_final.sh human/score.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cmd="${1:-build}"
if [[ "$cmd" == build ]]; then
  python stage2_human_eval.py build --n "${HUMAN_N:-100}" --raters "${RATERS:-3}" --conditions ${HUMAN_CONDITIONS:-category_predicted prompt_gt random_0}
else
  python stage2_human_eval.py score 2>&1 | tee "$LOG_DIR/stage2_human_eval_score.log"
fi
