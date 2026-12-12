"""V-JEPA 2 video embeddings (the novelty measure for pixel models)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import read_video, sha256

_MODEL = {}


def _load(name, device):
    if name not in _MODEL:
        import torch
        from transformers import AutoModel, AutoVideoProcessor
        proc = AutoVideoProcessor.from_pretrained(name)
        model = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
        _MODEL[name] = (proc, model)
    return _MODEL[name]


def embedding(video, cfg, cache_dir):
    """Mean of the encoder tokens over uniformly sampled frames; cached as .npy."""
    v = cfg['validity']['vjepa']
    cache = Path(cache_dir) / f'{sha256(video)[:16]}.npy'
    if cache.exists():
        return np.load(cache)
    import torch
    device = f"cuda:{v.get('gpu', 0)}" if torch.cuda.is_available() else 'cpu'
    proc, model = _load(v['model'], device)
    frames, _ = read_video(video)
    idx = np.linspace(0, len(frames) - 1, v['frames']).round().astype(int)
    clip = np.stack([frames[i] for i in idx])  # T x H x W x C
    x = proc(torch.from_numpy(clip).permute(0, 3, 1, 2), return_tensors='pt').to(device)
    x = {k: (t.half() if t.is_floating_point() else t) for k, t in x.items()}
    with torch.no_grad():
        feats = model.get_vision_features(**x)
    e = feats.float().mean(dim=1).squeeze(0).cpu().numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, e)
    return e
