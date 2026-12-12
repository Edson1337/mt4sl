#!/usr/bin/env bash
# Workstation <-> Google Drive (rclone). Data and results live in Drive; the workstation keeps only what is in use.
#   bash setup/drive.sh pull   # Drive -> WSL: splits and sample videos (not the 43 GB zip)
#   bash setup/drive.sh push   # WSL -> Drive: the workstation work folder (end of every shift)
# Once: rclone config  (remote "gdrive", type "drive", scope "drive").
set -euo pipefail
REMOTE=${MT4SL_REMOTE:-gdrive:mt4sl}
case "${1:-}" in
  pull) rclone copy "$REMOTE/data/ASL_Citizen" "$HOME/data/ASL_Citizen" --progress ;;
  push) rclone copy "$HOME/mt4sl_work" "$REMOTE/work_workstation" --progress ;;
  *) echo "usage: bash setup/drive.sh pull|push"; exit 1 ;;
esac
