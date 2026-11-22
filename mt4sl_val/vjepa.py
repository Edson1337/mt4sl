"""Embeddings de vídeo com o V-JEPA 2 (instrumento de medida da novidade para modelos de pixels)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import ler_video, sha256

_MODELO = {}


def _carregar(nome, dispositivo):
    if nome not in _MODELO:
        import torch
        from transformers import AutoModel, AutoVideoProcessor
        proc = AutoVideoProcessor.from_pretrained(nome)
        modelo = AutoModel.from_pretrained(nome, torch_dtype=torch.float16).to(dispositivo).eval()
        _MODELO[nome] = (proc, modelo)
    return _MODELO[nome]


def embedding(video, cfg, pasta_cache):
    """Média dos tokens do codificador para quadros amostrados uniformemente; resultado em cache (.npy)."""
    v = cfg['filtro']['vjepa']
    cache = Path(pasta_cache) / f'{sha256(video)[:16]}.npy'
    if cache.exists():
        return np.load(cache)
    import torch
    disp = f"cuda:{v.get('gpu', 0)}" if torch.cuda.is_available() else 'cpu'
    proc, modelo = _carregar(v['modelo'], disp)
    quadros, _ = ler_video(video)
    idx = np.linspace(0, len(quadros) - 1, v['quadros']).round().astype(int)
    clipe = np.stack([quadros[i] for i in idx])  # T x H x W x C
    entrada = proc(torch.from_numpy(clipe).permute(0, 3, 1, 2), return_tensors='pt').to(disp)
    entrada = {k: (t.half() if t.is_floating_point() else t) for k, t in entrada.items()}
    with torch.no_grad():
        feats = modelo.get_vision_features(**entrada)
    e = feats.float().mean(dim=1).squeeze(0).cpu().numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, e)
    return e
