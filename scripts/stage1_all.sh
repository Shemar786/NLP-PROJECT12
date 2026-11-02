#!/usr/bin/env bash
# Stage 1 (emotion understanding): extract -> select layers -> features -> probes.
# Pilot first:  LIMIT=5 scripts/stage1_all.sh   then full:  scripts/stage1_all.sh
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$DIR/stage1_extract.sh"
"$DIR/stage1_select_layers.sh"
"$DIR/stage1_features.sh"
"$DIR/stage1_probes.sh"
