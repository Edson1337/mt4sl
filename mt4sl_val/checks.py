"""Environment checks before running: GPU, memory, ffmpeg, conda environments and data."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


def _cmd(c):
    try:
        return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f'error: {e}'


def check(cfg) -> pd.DataFrame:
    rows = []

    def add(group, item, ok, detail=''):
        rows.append({'group': group, 'item': item, 'ok': bool(ok), 'detail': detail})

    where = 'Colab' if cfg.get('profile') == 'colab' else 'WSL'
    gpus = _cmd('nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader')
    add('system', f'GPUs visible on {where}', 'error' not in gpus and gpus, gpus.replace('\n', ' | '))
    mem = _cmd("free -g | awk '/Mem:/ {print $2}'")
    add('system', 'memory >= 8 GB', mem.isdigit() and int(mem) >= 8, f'{mem} GB')
    add('system', 'ffmpeg', shutil.which('ffmpeg') is not None)
    expected = {s.get('conda_env') for s in cfg['sut'].values() if s.get('enabled')} - {None}
    if expected:
        try:
            names = {Path(e).name for e in json.loads(_cmd('conda env list --json'))['envs']}
        except Exception:
            names = set()
        for e in sorted(expected):
            add('conda environments', e, e in names)
    if cfg.get('colab'):
        v = sys.version_info
        add('Colab', f'Python {v.major}.{v.minor} (MediaPipe 0.10.15 supports up to 3.12)', v[:2] <= (3, 12),
            'on 3.13+, pick an older runtime version')
        add('Colab', 'Google Drive mounted', Path(cfg['colab']['drive_folder']).parent.exists(), cfg['colab']['drive_folder'])
        add('Colab', 'ASL Citizen authorized in the cloud', cfg['colab'].get('asl_citizen_authorized'),
            'see README, Colab section')
    a = Path(cfg['paths']['asl_citizen'])
    add('data', 'ASL Citizen: videos', (a / cfg['asl_citizen']['videos']).exists(), str(a))
    for name, rel in cfg['asl_citizen']['splits'].items():
        add('data', f'ASL Citizen: {name} split', (a / rel).exists(), rel)
    for n, s in cfg['sut'].items():
        add('SUT', n, s.get('enabled'), 'enabled' if s.get('enabled') else 'disabled in config.yaml')
    return pd.DataFrame(rows)
