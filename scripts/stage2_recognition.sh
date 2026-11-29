#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
use_gpu; gemma_args
python stage2_recognition.py --split "${SPLIT:-validation}" --bootstrap "${BOOTSTRAP:-2000}" "${GEMMA_ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/stage2_recognition_${SPLIT:-validation}.log"
