"""Utilidades: configuração, hash, execução em ambientes conda, vídeo e cronometragem."""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml


# ------------------------------------------------------------------ configuração
def _expand(obj):
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    if isinstance(obj, str) and (obj.startswith('~') or '$' in obj):
        return os.path.expandvars(os.path.expanduser(obj))
    return obj


class Config(dict):
    """Dicionário com acesso por ponto e caminhos já expandidos."""

    def __getattr__(self, k):
        v = self[k]
        return Config(v) if isinstance(v, dict) else v

    @property
    def trabalho(self) -> Path:
        p = Path(self['pastas']['trabalho'])
        p.mkdir(parents=True, exist_ok=True)
        return p

    def pasta(self, *partes) -> Path:
        p = self.trabalho.joinpath(*partes)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _mesclar(base, extra):
    """Sobrepõe `extra` a `base` recursivamente (dicionários se mesclam, o resto é trocado)."""
    r = dict(base)
    for k, v in extra.items():
        r[k] = _mesclar(r[k], v) if isinstance(v, dict) and isinstance(r.get(k), dict) else v
    return r


def carregar_config(caminho='config.yaml', perfil=None) -> Config:
    """Lê o config.yaml e, se houver perfil (argumento ou MT4SL_PERFIL), sobrepõe config.<perfil>.yaml."""
    with open(caminho, encoding='utf-8') as f:
        dados = yaml.safe_load(f)
    perfil = perfil or os.environ.get('MT4SL_PERFIL')
    if perfil:
        with open(Path(caminho).with_name(f'config.{perfil}.yaml'), encoding='utf-8') as f:
            dados = _mesclar(dados, yaml.safe_load(f) or {})
        dados['perfil'] = perfil
    return Config(_expand(dados))


# ------------------------------------------------------------------ arquivos
def sha256(caminho, bloco=1 << 20) -> str:
    h = hashlib.sha256()
    with open(caminho, 'rb') as f:
        for b in iter(lambda: f.read(bloco), b''):
            h.update(b)
    return h.hexdigest()


def salvar_json(obj, caminho):
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def ler_json(caminho):
    with open(caminho, encoding='utf-8') as f:
        return json.load(f)


# ------------------------------------------------------------------ execução
def conda_base() -> str:
    try:
        return subprocess.check_output(['conda', 'info', '--base'], text=True).strip()
    except Exception:
        return os.path.expanduser('~/miniconda3')


def rodar_no_ambiente(ambiente: str | None, comando: str, cwd=None, env_extra=None, log=None, gpu=None) -> float:
    """Executa um comando de shell dentro de um ambiente conda e devolve o tempo em segundos.

    Levanta RuntimeError com o fim do log quando o comando falha.
    """
    ativar = ''
    if ambiente:
        ativar = f'source {shlex.quote(conda_base())}/etc/profile.d/conda.sh && conda activate {shlex.quote(ambiente)} && '
    env = os.environ.copy()
    env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')  # numeração igual à do nvidia-smi (as duas placas são iguais)
    env['MPLBACKEND'] = 'Agg'  # o Jupyter exporta o backend inline, que não existe nos outros ambientes
    if Path('/usr/lib/wsl/lib').is_dir():  # o cuDNN 8 abre "libcuda.so", que no WSL só existe nesta pasta
        env['LD_LIBRARY_PATH'] = ':'.join(filter(None, ['/usr/lib/wsl/lib', env.get('LD_LIBRARY_PATH')]))
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    t0 = time.time()
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'w', encoding='utf-8') as fl:
            r = subprocess.run(['bash', '-lc', ativar + comando], cwd=cwd, env=env, stdout=fl, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(['bash', '-lc', ativar + comando], cwd=cwd, env=env)
    dt = time.time() - t0
    if r.returncode != 0:
        fim = ''
        if log and Path(log).exists():
            fim = ''.join(Path(log).read_text(encoding='utf-8', errors='replace').splitlines(True)[-40:])
        raise RuntimeError(f'Comando falhou ({r.returncode}): {comando}\n--- fim do log ---\n{fim}')
    return dt


@contextmanager
def cronometro(registro: dict, chave: str):
    t0 = time.time()
    yield
    registro[chave] = registro.get(chave, 0.0) + time.time() - t0


# ------------------------------------------------------------------ vídeo
def ler_video(caminho, max_quadros=None):
    """Lê um vídeo como lista de quadros RGB (uint8) e devolve (quadros, fps)."""
    import cv2
    cap = cv2.VideoCapture(str(caminho))
    if not cap.isOpened():
        raise FileNotFoundError(caminho)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    quadros = []
    while True:
        ok, q = cap.read()
        if not ok:
            break
        quadros.append(cv2.cvtColor(q, cv2.COLOR_BGR2RGB))
        if max_quadros and len(quadros) >= max_quadros:
            break
    cap.release()
    return quadros, float(fps)


def gravar_video(quadros_ou_pasta, caminho, fps, padrao='frame_%05d.png'):
    """Grava MP4 (H.264, yuv420p) com ffmpeg; aceita lista de quadros RGB ou pasta de PNGs."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    if not isinstance(quadros_ou_pasta, (str, Path)):
        import cv2
        tmp = caminho.parent / (caminho.stem + '_quadros')
        tmp.mkdir(exist_ok=True)
        for i, q in enumerate(quadros_ou_pasta):
            cv2.imwrite(str(tmp / (padrao % i)), cv2.cvtColor(q, cv2.COLOR_RGB2BGR))
        pasta = tmp
    else:
        pasta = Path(quadros_ou_pasta)
    if shutil.which('ffmpeg'):
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{fps:.4f}', '-i', str(pasta / padrao),
               '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(caminho)]
        subprocess.run(cmd, check=True)
    else:
        import cv2
        arqs = sorted(pasta.glob('*.png'))
        h, w = cv2.imread(str(arqs[0])).shape[:2]
        vw = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for a in arqs:
            vw.write(cv2.imread(str(a)))
        vw.release()
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)
    return caminho


def extrair_quadros(video, pasta, padrao='frame_%05d.png'):
    """Extrai todos os quadros de um vídeo em PNG e devolve (n_quadros, fps, (largura, altura))."""
    import cv2
    quadros, fps = ler_video(video)
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(quadros):
        cv2.imwrite(str(pasta / (padrao % i)), cv2.cvtColor(q, cv2.COLOR_RGB2BGR))
    h, w = quadros[0].shape[:2]
    return len(quadros), fps, (w, h)
