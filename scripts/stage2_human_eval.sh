#!/usr/bin/env bash
# Stage 2d: blind pairwise human evaluation.
#   scripts/stage2_human_eval.sh build   -> results/stage2/human_eval/sheet_rater*.csv (+ hidden key.csv)
#   scripts/stage2_human_eval.sh score   -> reads human_eval/ratings/*.csv, writes summary.json
# Env (build): RATERS=2  HUMAN_CONDITIONS="category_predicted intensity combined prompt_gt random_0"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cmd="${1:-build}"
if [[ "$cmd" == build ]]; then
  python stage2_human_eval.py build --raters "${RATERS:-2}" --conditions ${HUMAN_CONDITIONS:-category_predicted intensity combined prompt_gt random_0}
else
  python stage2_human_eval.py score 2>&1 | tee "$LOG_DIR"/stage2_human_eval_score.log
fi
