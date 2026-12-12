"""Utilities: configuration, hashing, running commands in conda environments and reading video."""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml


# ------------------------------------------------------------------ configuration
def _expand(obj):
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    if isinstance(obj, str) and (obj.startswith('~') or '$' in obj):
        return os.path.expandvars(os.path.expanduser(obj))
    return obj


class Config(dict):
    """Dict with attribute access and expanded paths."""

    def __getattr__(self, k):
        if k not in self:  # AttributeError (not KeyError) keeps copy/pickle working
            raise AttributeError(k)
        v = self[k]
        return Config(v) if isinstance(v, dict) else v

    @property
    def work(self) -> Path:
        p = Path(self['paths']['work'])
        p.mkdir(parents=True, exist_ok=True)
        return p

    def folder(self, *parts) -> Path:
        p = self.work.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _merge(base, extra):
    """Overlay `extra` on `base` recursively (dicts merge, everything else is replaced)."""
    r = dict(base)
    for k, v in extra.items():
        r[k] = _merge(r[k], v) if isinstance(v, dict) and isinstance(r.get(k), dict) else v
    return r


def load_config(path='config.yaml', profile=None) -> Config:
    """Read config.yaml and, given a profile (argument or MT4SL_PROFILE), overlay config.<profile>.yaml."""
    with open(path, encoding='utf-8') as f:
        data = yaml.safe_load(f)
    profile = profile or os.environ.get('MT4SL_PROFILE')
    if profile:
        with open(Path(path).with_name(f'config.{profile}.yaml'), encoding='utf-8') as f:
            data = _merge(data, yaml.safe_load(f) or {})
        data['profile'] = profile
    return Config(_expand(data))


# ------------------------------------------------------------------ files
def sha256(path, block=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ------------------------------------------------------------------ execution
def conda_base() -> str:
    try:
        return subprocess.check_output(['conda', 'info', '--base'], text=True).strip()
    except Exception:
        return os.path.expanduser('~/miniconda3')


def run_in_env(env_name: str | None, command: str, cwd=None, env_extra=None, log=None, gpu=None) -> float:
    """Run a shell command inside a conda environment (or none) and return the elapsed seconds.

    Raises RuntimeError with the tail of the log when the command fails.
    """
    activate = ''
    if env_name:
        activate = f'source {shlex.quote(conda_base())}/etc/profile.d/conda.sh && conda activate {shlex.quote(env_name)} && '
    env = os.environ.copy()
    env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')  # same numbering as nvidia-smi (both cards are identical)
    env['MPLBACKEND'] = 'Agg'  # Jupyter exports the inline backend, which does not exist in other environments
    if Path('/usr/lib/wsl/lib').is_dir():  # cuDNN 8 opens "libcuda.so", which on WSL only exists here
        env['LD_LIBRARY_PATH'] = ':'.join(filter(None, ['/usr/lib/wsl/lib', env.get('LD_LIBRARY_PATH')]))
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    t0 = time.time()
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'w', encoding='utf-8') as fl:
            r = subprocess.run(['bash', '-lc', activate + command], cwd=cwd, env=env, stdout=fl, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(['bash', '-lc', activate + command], cwd=cwd, env=env)
    dt = time.time() - t0
    if r.returncode != 0:
        tail = ''
        if log and Path(log).exists():
            tail = ''.join(Path(log).read_text(encoding='utf-8', errors='replace').splitlines(True)[-40:])
        raise RuntimeError(f'Command failed ({r.returncode}): {command}\n--- end of log ---\n{tail}')
    return dt


# ------------------------------------------------------------------ video
def read_video(path, max_frames=None):
    """Read a video as a list of RGB frames (uint8); returns (frames, fps)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, q = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(q, cv2.COLOR_BGR2RGB))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return frames, float(fps)


def write_video(frames, path, fps):
    """Write RGB uint8 frames as H.264 MP4 (yuv420p, near-lossless CRF 17) with ffmpeg."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
           '-r', f'{fps:.4f}', '-i', '-', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-crf', '17',
           '-pix_fmt', 'yuv420p', str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(np.stack(frames)).tobytes(), check=True)
    return path
