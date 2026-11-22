#!/usr/bin/env bash
# Sobe o Jupyter no WSL aceitando conexões do Colab. Copie a URL com "?token=" e cole em
# Colab > Conectar > Conectar a um ambiente de execução local.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mt4sl
cd "$(dirname "$0")/.."
mkdir -p content   # o painel de arquivos do Colab procura /content no diretório do Jupyter
jupyter notebook \
  --NotebookApp.allow_origin='https://colab.research.google.com' \
  --port=8888 \
  --NotebookApp.port_retries=0 \
  --NotebookApp.allow_credentials=True \
  --no-browser
