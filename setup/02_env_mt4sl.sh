#!/usr/bin/env bash
# Ambiente principal do notebook: MediaPipe, métricas, smplx (recuperação de parâmetros), V-JEPA 2 e Jupyter.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"

conda create -y -n mt4sl python=3.10
conda activate mt4sl
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
# versões presas: o MediaPipe 0.10.14 não funciona com protobuf 5 nem com numpy 2
pip install "numpy<2" "protobuf>=4.25.3,<5" mediapipe==0.10.14 "pandas==2.2.3" "matplotlib<3.10" \
  "opencv-python<4.12" "opencv-contrib-python<4.12" scipy pyyaml tqdm numba smplx gdown "huggingface_hub[cli]" \
  "transformers>=4.53,<5" accelerate "notebook==6.5.7" ipykernel ipywidgets
python -m ipykernel install --user --name mt4sl --display-name "mt4sl (WSL)"

# segmentação de vértices do SMPL-X (Meshcapade), usada para pintar roupa e pele no Blender
wget -q -O "$HOME/ferramentas/smplx_vert_segmentation.json" \
  https://raw.githubusercontent.com/Meshcapade/wiki/main/assets/SMPL_body_segmentation/smplx/smplx_vert_segmentation.json
python -c "import mediapipe, torch, smplx; print('ok: mediapipe', mediapipe.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"
