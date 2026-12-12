#!/usr/bin/env bash
# Start Jupyter on WSL accepting connections from Colab. Copy the URL with "?token=" and paste it into
# Colab > Connect > Connect to a local runtime.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mt4sl
cd "$(dirname "$0")/.."
mkdir -p content   # the Colab file panel looks for /content in the Jupyter directory
jupyter notebook --NotebookApp.allow_origin='https://colab.research.google.com' --port=8888 \
  --NotebookApp.port_retries=0 --NotebookApp.allow_credentials=True --no-browser
