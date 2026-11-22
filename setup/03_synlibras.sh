#!/usr/bin/env bash
# SynLibras: repositório, ambiente próprio (PyTorch 1.12) e checkpoint pré-treinado (~860 MB, Google Drive).
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
cd "$HOME/ferramentas"

[ -d SynLibras ] || git clone https://github.com/ReplicAI/SynLibras.git
conda create -y -n synlibras python=3.8
conda activate synlibras
pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install matplotlib "numpy<1.25" Pillow tensorboard scikit-image gdown

mkdir -p SynLibras/checkpoints && cd SynLibras/checkpoints
if [ ! -f phoenix256_vvix_0/checkpoint_valid.pt ]; then
  gdown 1i5nQyz8tjFv1JZ2P4NQOoiwnFutbyirl -O synlibras_download
  if unzip -tq synlibras_download >/dev/null 2>&1; then unzip -oq synlibras_download; fi
  # organiza como o SynLibras espera: checkpoints/phoenix256_vvix_0/checkpoint_valid.pt
  python - <<'EOF'
import pathlib, shutil
raiz = pathlib.Path('.')
achados = [p for p in raiz.rglob('*.pt') if p.name.startswith('checkpoint')]
destino = raiz / 'phoenix256_vvix_0'
destino.mkdir(exist_ok=True)
if not achados and pathlib.Path('synlibras_download').exists():
    shutil.copy('synlibras_download', destino / 'checkpoint_valid.pt'); print('arquivo baixado tratado como o checkpoint')
for p in achados:
    alvo = destino / ('checkpoint_valid.pt' if 'valid' in p.name or len(achados) == 1 else p.name)
    if p.resolve() != alvo.resolve():
        shutil.copy(p, alvo)
    print('checkpoint:', alvo)
EOF
fi
ls -la phoenix256_vvix_0
python -c "import torch; print('synlibras ok | CUDA', torch.cuda.is_available())"
