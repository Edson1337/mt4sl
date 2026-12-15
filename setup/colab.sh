#!/usr/bin/env bash
# Setup on a hosted Colab VM (cloud GPU). Same as 02_env_mt4sl.sh + 03_suts.sh without conda: the pinned versions go
# into Colab's own Python. Run from the repository root. The kernel must restart afterwards (numpy and protobuf change);
# the notebook cell does that.
set -euo pipefail

PY=python
v=$($PY -c 'import sys; print("%d%02d" % sys.version_info[:2])')
if [ "$v" -gt 312 ]; then
  # MediaPipe 0.10.15 stops at Python 3.12 and the Colab CLI cannot pick an older runtime: separate 3.10 venv (the workstation version).
  # The notebook then runs headless in it (setup/colab_run.sh), not in Colab's own kernel.
  echo "Python $($PY -V) is too new for MediaPipe 0.10.15: creating a Python 3.10 venv (as on the workstation) in /content/venv312"
  command -v uv >/dev/null || pip install -q uv
  [ -x /content/venv312/bin/python ] || uv venv -q --python 3.10 /content/venv312
  PY=/content/venv312/bin/python
  uv pip install -q --python $PY pip nbconvert ipykernel
  $PY -m ipykernel install --user --name mt4sl312 >/dev/null  # explicit kernel: Colab's own python3 kernel is 3.13
  # Colab's IPython config (system dirs and ~/.ipython) loads google.colab, which is not in this venv:
  # the kernel skips every system config dir and uses a clean IPYTHONDIR
  $PY - <<'PYEOF'
import json, pathlib, sys
p = pathlib.Path.home() / '.local/share/jupyter/kernels/mt4sl312/kernel.json'
k = json.loads(p.read_text())
launch = ('import IPython.core.application as a; a.SYSTEM_CONFIG_DIRS[:] = []; a.ENV_CONFIG_DIRS[:] = []; '
          'from ipykernel.kernelapp import launch_new_instance; launch_new_instance()')
k['argv'] = [sys.executable, '-c', launch, '-f', '{connection_file}']
k['env'] = {'IPYTHONDIR': '/content/.ipython_mt4sl'}
p.write_text(json.dumps(k, indent=1))
PYEOF
fi
# same versions as the workstation; torch 2.4.1+cu121 does not run on Blackwell GPUs (G4)
$PY -m pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install -q "numpy<2" "protobuf>=4.25.3,<5" mediapipe==0.10.15 "pandas==2.2.3" "matplotlib<3.10" \
  "opencv-python<4.12" "opencv-contrib-python<4.12" scipy pyyaml tqdm numba pydantic langgraph openai anthropic "transformers>=4.53,<5" accelerate

mkdir -p "$HOME/tools" "$HOME/data" /content/drive/MyDrive/mt4sl/data/ASL_Citizen
# data lives in Drive; ~/data/ASL_Citizen points there, so the config.yaml paths work unchanged
ln -sfn /content/drive/MyDrive/mt4sl/data/ASL_Citizen "$HOME/data/ASL_Citizen"
bash "$(dirname "$0")/03_suts.sh"
$PY -c "import mediapipe, torch; print('ok: mediapipe', mediapipe.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
