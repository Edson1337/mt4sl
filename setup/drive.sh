#!/usr/bin/env bash
# Workstation <-> Google Drive (rclone). Os dados e os resultados moram no Drive; a workstation só guarda o que está usando.
#   bash setup/drive.sh baixar   # Drive -> WSL: partições e vídeos da amostra (sem o zip de 43 GB)
#   bash setup/drive.sh enviar   # WSL -> Drive: pasta de trabalho da workstation (fim de cada turno)
# Uma vez: sudo apt-get install -y rclone && rclone config  (remote "gdrive", tipo "drive", escopo "drive").
set -euo pipefail
REMOTO=${MT4SL_REMOTO:-gdrive:mt4sl}
case "${1:-}" in
  baixar) rclone copy "$REMOTO/dados/ASL_Citizen" "$HOME/dados/ASL_Citizen" --progress ;;
  enviar) rclone copy "$HOME/mt4sl_val_trabalho" "$REMOTO/trabalho_workstation" --progress ;;
  *) echo "uso: bash setup/drive.sh baixar|enviar"; exit 1 ;;
esac
