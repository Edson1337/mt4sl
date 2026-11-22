#!/usr/bin/env bash
# Modelos sob teste: código e pesos oficiais do ASL Citizen (I3D e ST-GCN). Rodam no ambiente mt4sl.
set -euo pipefail
cd "$HOME/ferramentas"
[ -d ASL-citizen-code ] || git clone https://github.com/microsoft/ASL-citizen-code.git
mkdir -p asl_citizen_pesos && cd asl_citizen_pesos
for z in I3D stgcn; do
  [ -f "ASL_citizen_${z}_weights.pt" ] || {
    wget -q --show-progress "https://github.com/microsoft/ASL-citizen-code/releases/download/checkpoints_v1/ASL_citizen_${z}_weights.zip"
    unzip -oq "ASL_citizen_${z}_weights.zip" && rm "ASL_citizen_${z}_weights.zip"; }
done
ls -l "$HOME/ferramentas/asl_citizen_pesos"
