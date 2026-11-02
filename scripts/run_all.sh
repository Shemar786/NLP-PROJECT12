#!/usr/bin/env bash
# Full pipeline. Lexical stages always run; Gemma stages run only with RUN_GEMMA=1.
# Usage: scripts/run_all.sh        |  RUN_GEMMA=1 LIMIT=5 scripts/run_all.sh
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$DIR/prepare_data.sh"
"$DIR/run_esconv.sh" baselines
"$DIR/run_emotwics.sh"
if [[ "${RUN_GEMMA:-0}" == 1 ]]; then
  "$DIR/run_gemma_pilot.sh"
  "$DIR/run_probes.sh"
fi
