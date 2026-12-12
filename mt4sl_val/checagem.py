"""Checagem do ambiente antes de rodar: GPU, memória do WSL, ffmpeg, ambientes conda, dados e arquivos licenciados."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd

from . import smplx_pipeline, synlibras


def _cmd(c):
    try:
        return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f'erro: {e}'


def checar(cfg) -> pd.DataFrame:
    linhas = []

    def add(grupo, item, ok, detalhe=''):
        linhas.append({'grupo': grupo, 'item': item, 'ok': bool(ok), 'detalhe': detalhe})

    onde = 'Colab' if cfg.get('perfil') == 'colab' else 'WSL'
    gpus = _cmd('nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader')
    add('sistema', f'GPUs visíveis no {onde}', 'erro' not in gpus and gpus, gpus.replace('\n', ' | '))
    minimo = 18 if cfg['smplx'].get('ativo') else 8  # os 18 GB eram para o DexAvatar
    mem = _cmd("free -g | awk '/Mem:/ {print $2}'")
    add('sistema', f'memória >= {minimo} GB', mem.isdigit() and int(mem) >= minimo, f'{mem} GB')
    add('sistema', 'ffmpeg', shutil.which('ffmpeg') is not None)
    try:
        import json
        nomes = {Path(e).name for e in json.loads(_cmd('conda env list --json'))['envs']}
    except Exception:
        nomes = set()
    esperados = {s.get('ambiente_conda') for s in cfg['sut'].values() if s.get('ativo')}
    if cfg['synlibras'].get('ativo'):
        esperados.add(cfg['synlibras']['ambiente_conda'])
    if cfg['smplx'].get('ativo'):
        esperados |= {'dexavatar', 'smpler_x', 'sapiens_lite'}
    esperados -= {None}
    for e in sorted(esperados):
        add('ambientes conda', e, e in nomes)
    if cfg.get('colab'):
        import sys
        v = sys.version_info
        add('Colab', f'Python {v.major}.{v.minor} (MediaPipe 0.10.14 vai até 3.12)', v[:2] <= (3, 12),
            'se for 3.13+, escolha uma versão anterior do ambiente de execução')
        add('Colab', 'Google Drive montado', Path(cfg['colab']['pasta_drive']).parent.exists(), cfg['colab']['pasta_drive'])
        add('Colab', 'ASL Citizen autorizado na nuvem', cfg['colab'].get('asl_citizen_autorizado'),
            'decisão com o orientador; ver README, seção Colab')
    a = Path(cfg['pastas']['asl_citizen'])
    add('dados', 'ASL Citizen: vídeos', (a / cfg['asl_citizen']['videos']).exists(), str(a))
    for nome, rel in cfg['asl_citizen']['splits'].items():
        add('dados', f'ASL Citizen: partição {nome}', (a / rel).exists(), rel)
    if cfg['synlibras'].get('ativo'):
        ap = Path(cfg['pastas']['aparencias'])
        n_ap = len([p for p in ap.glob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]) if ap.exists() else 0
        add('dados', 'fotos de aparência (SynLibras)', n_ap >= cfg['identidades']['n_por_semente'], f'{n_ap} imagens em {ap}')
        c = synlibras.checar(cfg)
        add('SynLibras', 'repositório', c['repo'], cfg['synlibras']['repo'])
        add('SynLibras', 'checkpoint', c['checkpoint'], c['caminho_checkpoint'])
    if cfg['smplx'].get('ativo'):
        for item, ok in smplx_pipeline.checar(cfg).items():
            add('SMPL-X', item, ok)
    for n, s in cfg['sut'].items():
        add('SUT', n, s.get('ativo'), 'ativo' if s.get('ativo') else 'inativo no config.yaml')
    return pd.DataFrame(linhas)
