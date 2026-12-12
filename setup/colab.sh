#!/usr/bin/env bash
# Instalação numa VM hospedada do Colab (GPU da nuvem). Equivale a 02_env_mt4sl.sh + 06_suts.sh, sem conda:
# as versões presas vão para o Python do próprio Colab. Rode a partir da raiz do repositório.
# Depois deste script o kernel precisa reiniciar (numpy e protobuf mudam de versão); a célula do notebook faz isso.
set -euo pipefail

v=$(python -c 'import sys; print("%d%02d" % sys.version_info[:2])')
if [ "$v" -gt 312 ]; then
  echo "Python $(python -V) não tem MediaPipe 0.10.14. No Colab: Ambiente de execução > Alterar o tipo >"
  echo "versão do ambiente de execução anterior (com Python 3.12 ou menor)."; exit 1
fi

# Mesmas versões da workstation (setup/02_env_mt4sl.sh); torch 2.4.1+cu121 não roda em GPUs Blackwell (G4).
pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q "numpy<2" "protobuf>=4.25.3,<5" mediapipe==0.10.14 "pandas==2.2.3" "matplotlib<3.10" \
  "opencv-python<4.12" "opencv-contrib-python<4.12" scipy pyyaml tqdm numba gdown \
  "transformers>=4.53,<5" accelerate

mkdir -p "$HOME/ferramentas" "$HOME/dados" /content/drive/MyDrive/mt4sl/dados/ASL_Citizen
# os dados ficam no Drive; ~/dados/ASL_Citizen aponta para lá, então os caminhos do config.yaml valem sem mudança
ln -sfn /content/drive/MyDrive/mt4sl/dados/ASL_Citizen "$HOME/dados/ASL_Citizen"
bash "$(dirname "$0")/06_suts.sh"
python -c "import mediapipe, torch; print('ok: mediapipe', mediapipe.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
