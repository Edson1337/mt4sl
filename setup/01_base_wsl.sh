#!/usr/bin/env bash
# Pacotes do sistema, Miniforge (conda sem termos de uso do canal defaults) e checagem da GPU no WSL.
# Antes: driver NVIDIA recente instalado no WINDOWS (não instale driver dentro do WSL) e .wslconfig ajustado.
set -euo pipefail

sudo apt-get update
# no Ubuntu 24.04 a glib mudou de nome (transição t64)
if apt-cache show libglib2.0-0t64 >/dev/null 2>&1; then GLIB=libglib2.0-0t64; else GLIB=libglib2.0-0; fi
# gcc-12: o nvcc do CUDA 12.1 (DexAvatar) não aceita o gcc 13 padrão do Ubuntu 24.04
sudo apt-get install -y build-essential gcc-12 g++-12 git git-lfs wget curl unzip xz-utils ffmpeg \
  libgl1 libegl1 "$GLIB" libsm6 libxext6 libxrender1 libxi6 libxxf86vm1 libxfixes3 libxkbcommon0 libx11-6
grep -q CUDA_DEVICE_ORDER ~/.bashrc || echo 'export CUDA_DEVICE_ORDER=PCI_BUS_ID  # GPU 0 da CUDA = GPU 0 do nvidia-smi' >> ~/.bashrc

if ! command -v conda >/dev/null 2>&1; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  "$HOME/miniforge3/bin/conda" init bash
  echo ">> Feche e reabra o terminal do WSL e rode este script de novo para conferir a GPU."
  exit 0
fi

echo ">> GPUs vistas pelo WSL:"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
echo ">> Memória disponível no WSL (precisa de pelo menos 18 GB; ajuste o .wslconfig se for menor):"
free -g | awk '/Mem:/ {print $2 " GB"}'
mkdir -p "$HOME/ferramentas" "$HOME/dados"
