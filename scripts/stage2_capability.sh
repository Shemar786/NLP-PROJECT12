#!/usr/bin/env bash
# Compatibility entry point; capability evaluation is part of the main study runner.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/stage2_study.sh" capability "${1:-emotwics}"
