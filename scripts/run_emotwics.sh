#!/usr/bin/env bash
# EmoTwiCS Dutch multilabel cluster + arousal baselines -> results/emotwics/
# Usage: scripts/run_emotwics.sh [--seed 42] [--bootstrap 1000] [--audit-only]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ -f data/emotwics/full_dataset/emotwics_full_corpus.json ]] || { echo "EmoTwiCS not extracted; run scripts/prepare_data.sh first" >&2; exit 1; }
log "run_emotwics.py $*"
python run_emotwics.py "$@" 2>&1 | tee logs/run_emotwics.log
