#!/usr/bin/env bash
# Run the notebook headless on a Colab VM inside the Python 3.12 venv made by colab.sh (when the VM's Python is 3.13+).
# Run on the VM, inside tmux, after `colab drivemount`: bash setup/colab_run.sh [notebook]
# Outputs go to Drive (work_colab/), so they survive the session. The first notebook cell is skipped (no Colab kernel).
set -euo pipefail
cd "$(dirname "$0")/.."
NB="${1:-seed_validation.ipynb}"
OUT=/content/drive/MyDrive/mt4sl/work_colab
mkdir -p "$OUT"
[ -d /content/venv312 ] && source /content/venv312/bin/activate  # SUT commands call `python`: must be the venv's
env -u COLAB_RELEASE_TAG MT4SL_PROFILE=colab jupyter nbconvert --to notebook --execute "$NB" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=mt4sl312 --output-dir "$OUT" --output "${NB%.ipynb}_output.ipynb"
echo "outputs: $OUT/${NB%.ipynb}_output.ipynb"
