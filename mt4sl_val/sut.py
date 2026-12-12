"""Running the systems under test by external command, with a cache keyed by the input hash.

Command contract (see sut_wrapper.py): receives {video} and {output}; writes to {output} a JSON
{"topk": [["GLOSS", score], ...]} with glosses spelled as in the ASL Citizen CSVs.
Keypoint models may also have `command_keypoints`, which receives {keypoints} (.npz from mt4sl_val/keypoints.py)
instead of the video; the keypoint strategy uses it. For sentences, each top-k item is the space-separated gloss sequence.
"""
from __future__ import annotations

import shlex
from pathlib import Path

from .util import read_json, run_in_env, sha256


def predict(cfg, name, video, cache_dir, keypoints=False):
    s = cfg['sut'][name]
    output = Path(cache_dir) / name / f'{sha256(video)[:16]}.json'
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        q = shlex.quote(str(video))
        cmd = s['command_keypoints' if keypoints else 'command'].format(video=q, keypoints=q, output=shlex.quote(str(output)))
        for attempt in range(3):  # the I3D crashes with SIGSEGV in ~1 of 10 runs on WSL, unrelated to the video
            try:
                run_in_env(s.get('conda_env'), cmd, log=str(output) + '.log', gpu=s.get('gpu'))
                break
            except RuntimeError:
                if attempt == 2:
                    raise
    return [tuple(x) for x in read_json(output)['topk']]


def enabled(cfg, keypoints=False):
    return [n for n, s in cfg['sut'].items() if s.get('enabled') and (not keypoints or s.get('command_keypoints'))]


def predict_all(cfg, video, cache_dir, keypoints=False):
    return {n: predict(cfg, n, video, cache_dir, keypoints) for n in enabled(cfg, keypoints)}
