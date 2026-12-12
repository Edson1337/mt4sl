#!/usr/bin/env bash
# Systems under test: official ASL Citizen code and weights (I3D and ST-GCN). They run in the mt4sl environment.
set -euo pipefail
mkdir -p "$HOME/tools" && cd "$HOME/tools"
[ -d ASL-citizen-code ] || git clone https://github.com/microsoft/ASL-citizen-code.git
mkdir -p asl_citizen_weights && cd asl_citizen_weights
for z in I3D stgcn; do
  [ -f "ASL_citizen_${z}_weights.pt" ] || {
    wget -q --show-progress "https://github.com/microsoft/ASL-citizen-code/releases/download/checkpoints_v1/ASL_citizen_${z}_weights.zip"
    unzip -oq "ASL_citizen_${z}_weights.zip" && rm "ASL_citizen_${z}_weights.zip"; }
done
ls -l "$HOME/tools/asl_citizen_weights"
