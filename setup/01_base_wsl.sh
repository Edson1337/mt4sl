#!/usr/bin/env bash
# System packages, Miniforge (conda without the defaults-channel terms) and a GPU check on WSL.
# Before: a recent NVIDIA driver on WINDOWS (never install a driver inside WSL) and .wslconfig adjusted.
set -euo pipefail

sudo apt-get update
# on Ubuntu 24.04 glib was renamed (t64 transition)
if apt-cache show libglib2.0-0t64 >/dev/null 2>&1; then GLIB=libglib2.0-0t64; else GLIB=libglib2.0-0; fi
sudo apt-get install -y build-essential git wget curl unzip ffmpeg rclone libgl1 libegl1 "$GLIB" libsm6 libxext6 libxrender1
grep -q CUDA_DEVICE_ORDER ~/.bashrc || echo 'export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA GPU 0 = nvidia-smi GPU 0' >> ~/.bashrc

if ! command -v conda >/dev/null 2>&1; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  "$HOME/miniforge3/bin/conda" init bash
  echo ">> Close and reopen the WSL terminal and run this script again to check the GPU."
  exit 0
fi

echo ">> GPUs seen by WSL:"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
echo ">> Memory available to WSL:"
free -g | awk '/Mem:/ {print $2 " GB"}'
mkdir -p "$HOME/tools" "$HOME/data"
