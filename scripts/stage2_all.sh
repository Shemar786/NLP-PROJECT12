#!/usr/bin/env bash
# Stage 2 (emotion-aware steering): validation sweep -> judge -> freeze -> test -> judge -> analyze -> human-eval sheets.
# Requires Stage 1 (feature_sets.json at the steering layer). Inspect validation outputs before the test run:
#   STOP_AFTER_VALIDATION=1 scripts/stage2_all.sh
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLIT=validation "$DIR/stage2_generate.sh"
SPLIT=validation "$DIR/stage2_judge.sh"
SPLIT=validation "$DIR/stage2_analyze.sh"
[[ "${STOP_AFTER_VALIDATION:-0}" == 1 ]] && { echo "Validation done; review results/stage2/validation and frozen_config.json"; exit 0; }
SPLIT=test "$DIR/stage2_generate.sh"
SPLIT=test "$DIR/stage2_judge.sh"
SPLIT=test "$DIR/stage2_analyze.sh"
"$DIR/stage2_human_eval.sh" build
