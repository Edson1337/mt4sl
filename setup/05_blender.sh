#!/usr/bin/env bash
# Blender 4.2 LTS sem interface (renderização com Cycles na GPU via CUDA/OptiX do WSL).
set -euo pipefail
cd "$HOME/ferramentas"
V=4.2.3
if [ ! -x "blender-$V-linux-x64/blender" ]; then
  wget -q "https://download.blender.org/release/Blender4.2/blender-$V-linux-x64.tar.xz"
  tar -xf "blender-$V-linux-x64.tar.xz" && rm "blender-$V-linux-x64.tar.xz"
fi
"./blender-$V-linux-x64/blender" -b --factory-startup --python-expr \
  "import bpy; p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type='CUDA'; p.get_devices(); print('Dispositivos Cycles:', [(d.name, d.type) for d in p.devices])"
