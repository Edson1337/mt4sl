#!/usr/bin/env bash
# DexAvatar (WACV 2026) e suas dependências: ambientes dexavatar, smpler_x e sapiens_lite, checkpoints e modelos.
# Os modelos licenciados (SMPL-X e MANO) precisam ser baixados manualmente com a SUA conta; o script avisa onde colocar.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
cd "$HOME/ferramentas"
# compilação das extensões CUDA (torch-mesh-isect, detectron2) com o gcc 12, aceito pelo nvcc 12.1
export CC=gcc-12 CXX=g++-12 CUDAHOSTCXX=/usr/bin/g++-12 NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-12"
export CONDA_ALWAYS_YES=true   # o script do DexAvatar chama "conda install" sem -y
export TORCH_CUDA_ARCH_LIST="8.6"   # RTX A4000 (Ampere); compila só para esta arquitetura, mais rápido

[ -d DexAvatar ] || git clone https://github.com/kaustesseract/DexAvatar.git
cd DexAvatar

# --- Sapiens: o DexAvatar aponta para o commit 08dce79 do repositório da Meta (submódulo sem URL registrada)
if [ ! -f sapiens/lite/demo/vis_pose.py ]; then
  rm -rf sapiens && git clone https://github.com/facebookresearch/sapiens.git sapiens
  git -C sapiens checkout 08dce797f7b40f5b41388f518cac85535c3f5d13
fi
# vis_pose.py usa torch._inductor.config sem importá-lo; o PyTorch 2.4 não o carrega sozinho
grep -q '^import torch._inductor.config' sapiens/lite/demo/vis_pose.py || \
  sed -i 's/^import torch$/import torch\nimport torch._inductor.config/' sapiens/lite/demo/vis_pose.py

# --- ambiente principal do DexAvatar (Python 3.10, PyTorch 2.1.1, CUDA 12.1; compila extensões, demora)
if ! conda env list | grep -q "^dexavatar "; then
  conda create -n dexavatar -y python=3.10
  conda activate dexavatar
  # setuptools >= 81 removeu o pkg_resources, exigido para compilar o mmcv 1.3.9 com --no-build-isolation
  pip install "setuptools<70"
  bash scripts/env_install.sh
  # extensões CUDA usadas na otimização: o env_install.sh não para quando falham, e o neural_renderer nem está nele
  CUDA_HOME="$CONDA_PREFIX" pip install ./torch-mesh-isect ./neural_renderer --no-build-isolation --no-cache-dir
  python -c "import mesh_intersection, neural_renderer, detectron2, mmcv"
  bash scripts/bug_fix_dexavatar.sh
  conda deactivate
fi

# --- SMPLer-X (Python 3.8, PyTorch 1.12, mmcv-full 1.7.1). O README do DexAvatar cita preprocess/SMPLer-X,
#     mas a pasta fica na raiz do repositório.
if ! conda env list | grep -q "^smpler_x "; then
  conda create -n smpler_x python=3.8 -y
  conda activate smpler_x
  pip install torch==1.12.0+cu116 torchvision==0.13.0+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
  pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu116/torch1.12.0/index.html
  pip install -r SMPLer-X/requirements.txt
  (cd SMPLer-X/main/transformer_utils && pip install -v -e .)
  pip install setuptools==69.5.1 yapf==0.40.1 numpy==1.23.5
  # mesma correção do bug_fix_dexavatar.sh (torchgeometry com "1 - máscara bool"), que só cobre o ambiente dexavatar
  sed -i -E '/mask_c[0-9]/s/\(1 - /~(/g' "$(python -c 'import torchgeometry, os; print(os.path.dirname(torchgeometry.__file__))')/core/conversions.py"
  conda deactivate
fi

# --- Sapiens lite (PyTorch >= 2.2); roda sem detector, pois há uma pessoa por quadro
if ! conda env list | grep -q "^sapiens_lite "; then
  conda create -n sapiens_lite python=3.10 -y
  conda activate sapiens_lite
  # pelo pip: no Miniforge o "conda install pytorch" resolve para a versão CPU do conda-forge
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
  pip install opencv-python tqdm json-tricks
  conda deactivate
fi

# --- checkpoints públicos
conda activate mt4sl
mkdir -p checkpoints dexavatar_fitting/smplifyx
[ -f checkpoints/smpler_x_h32.pth.tar ] || gdown --folder https://drive.google.com/drive/folders/14Ih24pe0fuj6kK1YI03D_w6UAIrsDfFw -O checkpoints_drive || true
[ -d dexavatar_fitting/smplifyx/signbposer ] || gdown --folder https://drive.google.com/drive/folders/1GVftC_lTMqdBKm2sFwCHpRtl4DQ4lbtu -O priors_drive || true
SAP=sapiens/lite/torchscript/pose/checkpoints/sapiens_1b
mkdir -p "$SAP"
[ -f "$SAP/sapiens_1b_coco_wholebody_best_coco_wholebody_AP_727_torchscript.pt2" ] || \
  { # repositório com acesso restrito (gated): aceite os termos na página e rode "huggingface-cli login" antes
    huggingface-cli download noahcao/sapiens-pose-coco \
      sapiens_lite_host/torchscript/pose/checkpoints/sapiens_1b/sapiens_1b_coco_wholebody_best_coco_wholebody_AP_727_torchscript.pt2 \
      --local-dir /tmp/sapiens_hf && mv /tmp/sapiens_hf/sapiens_lite_host/torchscript/pose/checkpoints/sapiens_1b/*.pt2 "$SAP/"; } || true
(cd hamer && [ -d _DATA/hamer_ckpts ] || bash fetch_demo_data.sh) || true
# o gdown entrega zips: extrai cada um no lugar que o DexAvatar espera
[ -f checkpoints_drive/smpler_x_h32.pth.tar ] && mv checkpoints_drive/smpler_x_h32.pth.tar checkpoints/
[ -f checkpoints_drive/mmdet.zip ] && unzip -oq checkpoints_drive/mmdet.zip -d checkpoints/
[ -f checkpoints_drive/human_model_files.zip ] && unzip -oq checkpoints_drive/human_model_files.zip -d SMPLer-X/common/utils/
for z in priors_drive/sign*poser.zip; do [ -f "$z" ] && unzip -oq "$z" -d dexavatar_fitting/smplifyx/; done
conda deactivate

cat <<'MSG'

================ PASSOS MANUAIS ================
1. Organize o que veio do Google Drive (pastas checkpoints_drive/ e priors_drive/) assim:
     checkpoints/smpler_x_h32.pth.tar
     checkpoints/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth e mmdet_faster_rcnn_r50_fpn_coco.py
     dexavatar_fitting/smplifyx/signbposer/   e   dexavatar_fitting/smplifyx/signhposer/
2. SMPL-X (conta em https://smpl-x.is.tue.mpg.de): coloque SMPLX_NEUTRAL.npz e/ou .pkl (v1.1) em
     SMPLer-X/common/utils/human_model_files/smplx/
   (a pasta human_model_files do Drive dos autores mostra a estrutura completa que o SMPLer-X espera)
3. MANO (conta em https://mano.is.tue.mpg.de): coloque MANO_RIGHT.pkl em hamer/_DATA/data/mano/
4. Se o download do Sapiens pelo Hugging Face falhar, baixe o arquivo
     sapiens_1b_coco_wholebody_best_coco_wholebody_AP_727_torchscript.pt2
   em https://huggingface.co/noahcao/sapiens-pose-coco (aceite os termos e rode huggingface-cli login) e coloque em sapiens/lite/torchscript/pose/checkpoints/sapiens_1b/
Depois rode a célula de checagem do notebook: ela confere cada item.
================================================
MSG
