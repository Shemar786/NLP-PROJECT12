#!/usr/bin/env bash
# Unpack ESConv, verify its pinned hash, and verify/extract the licensed EmoTwiCS archive.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
if [[ ! -f data/ESConv.json ]]; then
  log "Unpacking ESConv_Release.zip -> data/"
  unzip -n -q ESConv_Release.zip
fi
EMOTWICS_ARCHIVE="${EMOTWICS_ARCHIVE:-$ROOT/EmoTwiCS_v1.zip}"
python prepare_data.py --emotwics-archive "$EMOTWICS_ARCHIVE" 2>&1 | tee logs/prepare_data.log
