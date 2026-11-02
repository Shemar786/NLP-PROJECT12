#!/usr/bin/env bash
# Verify and restore the Gemma Scope SAE checkpoints from the GitHub release assets.
# Download the release assets into release_assets/ first (or set RELEASE_DIR).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
RELEASE_DIR="${RELEASE_DIR:-$ROOT/release_assets}"
python restore_release_weights.py --release-dir "$RELEASE_DIR" --manifest SAE_Weights_Manifest.json --output weights 2>&1 | tee logs/restore_weights.log
