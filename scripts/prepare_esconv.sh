#!/usr/bin/env bash
# Unpack ESConv into data/ and verify the pinned release checksum (downloads it if the zip is absent).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
if [[ ! -f data/ESConv.json && -f ESConv_Release.zip ]]; then
  log "Unpacking ESConv_Release.zip -> data/"
  unzip -n -q ESConv_Release.zip
fi
python prepare_data.py 2>&1 | grep -v EmoTwiCS | tee logs/prepare_esconv.log
