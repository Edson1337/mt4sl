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

    gpus = _cmd('nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader')
    add('sistema', 'GPUs visíveis no WSL', 'erro' not in gpus and gpus, gpus.replace('\n', ' | '))
    mem = _cmd("free -g | awk '/Mem:/ {print $2}'")
    add('sistema', 'memória do WSL >= 18 GB', mem.isdigit() and int(mem) >= 18, f'{mem} GB (ajuste o .wslconfig)')
    add('sistema', 'ffmpeg', shutil.which('ffmpeg') is not None)
    try:
        import json
        nomes = {Path(e).name for e in json.loads(_cmd('conda env list --json'))['envs']}
    except Exception:
        nomes = set()
    esperados = ({cfg['synlibras']['ambiente_conda'], 'mt4sl', 'dexavatar', 'smpler_x', 'sapiens_lite'}
                 | {s.get('ambiente_conda') for s in cfg['sut'].values() if s.get('ativo')}) - {None}
    for e in sorted(esperados):
        add('ambientes conda', e, e in nomes)
    a = Path(cfg['pastas']['asl_citizen'])
    add('dados', 'ASL Citizen: vídeos', (a / cfg['asl_citizen']['videos']).exists(), str(a))
    for nome, rel in cfg['asl_citizen']['splits'].items():
        add('dados', f'ASL Citizen: partição {nome}', (a / rel).exists(), rel)
    ap = Path(cfg['pastas']['aparencias'])
    n_ap = len([p for p in ap.glob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]) if ap.exists() else 0
    add('dados', 'fotos de aparência (SynLibras)', n_ap >= cfg['identidades']['n_por_semente'], f'{n_ap} imagens em {ap}')
    if cfg['synlibras'].get('ativo'):
        c = synlibras.checar(cfg)
        add('SynLibras', 'repositório', c['repo'], cfg['synlibras']['repo'])
        add('SynLibras', 'checkpoint', c['checkpoint'], c['caminho_checkpoint'])
    if cfg['smplx'].get('ativo'):
        for item, ok in smplx_pipeline.checar(cfg).items():
            add('SMPL-X', item, ok)
    for n, s in cfg['sut'].items():
        add('SUT', n, s.get('ativo'), 'ativo' if s.get('ativo') else 'inativo no config.yaml')
    return pd.DataFrame(linhas)
