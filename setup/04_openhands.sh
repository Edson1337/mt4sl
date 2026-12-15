#!/usr/bin/env bash
# OpenHands (AI4Bharat) code and WLASL checkpoints: ST-GCN, SL-GCN, SignBERT (+ metadata).
# Usage: bash setup/04_openhands.sh [dest]   (default ~/tools; on Colab pass a Drive folder so it persists)
# Only code and weights: the WLASL videos are not downloaded here (C-UDA license, each person gets their own copy).
set -euo pipefail
DEST="${1:-$HOME/tools}"
mkdir -p "$DEST" && cd "$DEST"
[ -d OpenHands ] || git clone https://github.com/AI4Bharat/OpenHands.git
mkdir -p openhands_weights && cd openhands_weights
for m in stgcn slgcn bert metadata; do
  [ -d "wlasl_$m" ] || {
    wget -q --show-progress "https://github.com/AI4Bharat/OpenHands/releases/download/checkpoints_v1/wlasl_$m.zip"
    unzip -oq "wlasl_$m.zip" -d "wlasl_$m" && rm "wlasl_$m.zip"; }
done
find "$DEST/openhands_weights" \( -name '*.ckpt' -o -name '*.yaml' -o -name '*.json' \) | sort
