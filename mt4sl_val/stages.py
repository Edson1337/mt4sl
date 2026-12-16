"""Notebook stages. Each stage writes its results to disk and skips what is already done (resumable)."""
from __future__ import annotations

import zipfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import keypoints, perturbation, sample, sut, validity
from .util import read_json, save_json, sha256


# ------------------------------------------------------------------ sample and keypoints
def stage_sample(cfg, redo=False):
    if cfg.get('colab') and not cfg['colab'].get('asl_citizen_authorized'):
        raise PermissionError('colab profile: ASL Citizen videos on a Google VM need a recorded decision '
                              '(colab.asl_citizen_authorized in config.colab.yaml); see README, Colab section')
    dest = cfg.folder('sample') / 'manifest.csv'
    if dest.exists() and not redo:
        man = pd.read_csv(dest)
        man['exists'] = man.path.map(lambda c: Path(c).exists())  # videos may be extracted after the draw
    else:
        man = sample.build_sample(cfg)
        man.to_csv(dest, index=False)
    # the id becomes a folder name and a shell argument; some ASL Citizen ids contain spaces (e.g. "...-PICK 2")
    man['video_id'] = man.video_id.astype(str).str.replace(r'\s+', '_', regex=True)
    assert man.video_id.is_unique, 'duplicate ids after replacing spaces with _'
    return man


def stage_keypoints(cfg, videos: pd.DataFrame | list, subfolder='original'):
    """Extract (or load) keypoints for each video; accepts the manifest or a list of (id, path)."""
    folder = cfg.folder('keypoints', subfolder)
    items = list(zip(videos.video_id, videos.path)) if isinstance(videos, pd.DataFrame) else videos
    kps = {}
    for vid, path in tqdm(items, desc=f'keypoints ({subfolder})'):
        f = folder / f'{vid}.npz'
        try:
            kps[vid] = keypoints.load(f)
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):  # missing, or truncated by an older interrupted run
            keypoints.extract(path, f, complexity=cfg['keypoints']['mediapipe_complexity'])
            kps[vid] = keypoints.load(f)
    return kps


def stage_embeddings(cfg, videos):
    if not cfg['validity']['vjepa'].get('enabled'):
        return {}
    from . import vjepa
    folder = cfg.folder('embeddings')
    items = list(zip(videos.video_id, videos.path)) if isinstance(videos, pd.DataFrame) else videos
    return {vid: vjepa.embedding(c, cfg, folder) for vid, c in tqdm(items, desc='V-JEPA 2')}


def stage_thresholds(cfg, man, kps, emb):
    lim, dist, sign, inp = validity.compute_thresholds(man, kps, emb, cfg)
    save_json({'thresholds': lim, 'distributions': dist}, cfg.folder('thresholds') / 'thresholds.json')
    return lim, dist, sign, inp


# ------------------------------------------------------------------ generation
def stage_perturbed_keypoints(cfg, man, kps, idents, max_seeds=None, name='keypoints'):
    """Strategy for keypoint models: the perturbation goes straight to the SUT, no video is generated.

    The model discards appearance (it only sees MediaPipe), so rendering would only add the generator's artefact.
    The control is the seed itself; it measures the difference between our MediaPipe and the SUT's.
    """
    seeds = man[man.role == 'seed'].head(max_seeds) if max_seeds else man[man.role == 'seed']
    metas = []
    for s in seeds.itertuples():
        for ident in idents:
            folder = cfg.folder('generation', name, s.video_id, ident['id'])
            if (folder / 'meta.json').exists():
                metas.append(read_json(folder / 'meta.json'))
                continue
            t0 = time.time()
            new = keypoints.from_pixels(perturbation.new_identity_keypoints(keypoints.to_pixels(kps[s.video_id]), ident))
            f = folder / 'keypoints.npz'
            np.savez_compressed(f, **new)
            dt = time.time() - t0
            m = {'strategy': name, 'seed': s.video_id, 'identity': ident, 'video': None, 'keypoints': str(f),
                 'sha256': sha256(f), 'frames': int(new['pose'].shape[0]), 'times': {'perturbation_s': dt},
                 'total_time_s': dt}
            save_json(m, folder / 'meta.json')
            metas.append(m)
    return metas


# ------------------------------------------------------------------ evaluation
def stage_evaluation(cfg, man, kps, emb, lim, sign, inp, metas, filename='results.csv'):
    fps = cfg['keypoints']['analysis_fps']
    n_c1 = cfg['validity'].get('c1_frames', 32)
    gloss_of = dict(zip(man.video_id, man.gloss))
    cache = cfg.folder('sut_cache')
    rows = []
    for m in tqdm(metas, desc='filter C1-C3'):
        vid = f"{m['strategy']}/{m['seed']}/{m['identity']['id']}"
        eg = None
        if m.get('video') is None:  # keypoint strategy: keypoint SUTs only, no MediaPipe or V-JEPA
            kg = keypoints.load(m['keypoints'])
            topk = sut.predict_all(cfg, m['keypoints'], cache, keypoints=True)
        else:
            f = cfg.folder('keypoints', 'generated', m['strategy'], m['seed']) / f"{m['identity']['id']}.npz"
            if not f.exists():
                keypoints.extract(m['video'], f, complexity=cfg['keypoints']['mediapipe_complexity'])
            kg = keypoints.load(f)
            if emb:
                from . import vjepa
                eg = vjepa.embedding(m['video'], cfg, cfg.folder('embeddings'))
            topk = sut.predict_all(cfg, m['video'], cache)
        r = validity.evaluate(vid, m['seed'], gloss_of[m['seed']], man, sign, inp, emb, lim, kg, eg, fps, topk, n_c1)
        r.update(strategy=m['strategy'], identity=m['identity']['id'], total_time_s=m['total_time_s'],
                 hands_detected=validity.hand_rate(kg))
        rows.append(r)
    df = validity.compute_c2(pd.DataFrame(rows), kps, lim, cfg)
    df.to_csv(cfg.folder('evaluation') / filename, index=False)
    return df


def stage_sweep(cfg, man, kps, idents, emb, lim, sign, inp, factors=(1, 1.5, 2, 3)):
    """Keypoint perturbation with its intensity multiplied by each factor: C1, C2, C3 of keypoint SUTs and plausibility.

    Each factor is a number (applies to proportions, amplitude and rhythm) or a dict, e.g. {'amplitude': 3}.
    Implausible = some movement extreme (validity.kinematics) outside the 1%-99% range of the real sample videos; the
    'real (reference)' row shows how many real videos already fall outside (the base rate).
    Returns (summary per factor, fraction outside the range per measure, per-sample rows).
    """
    metas, labels = [], {}
    for f in factors:  # all-ones reuses the evaluated keypoint strategy; the others skip the control
        fc = perturbation.component_factors(f)
        one = all(v == 1 for v in fc.values())
        lab = f'x{f:g}' if not isinstance(f, dict) else 'p{proportions:g}_a{amplitude:g}_r{rhythm:g}'.format(**fc)
        name = 'keypoints' if one else f'keypoints_{lab}'
        labels[name] = 'x1' if one else lab
        ids_f = idents if one else [perturbation.scale_identity(i, f) for i in idents[1:]]
        metas += stage_perturbed_keypoints(cfg, man, kps, ids_f, name=name)
    df = stage_evaluation(cfg, man, kps, emb, lim, sign, inp, metas, filename='sweep.csv')
    real = pd.DataFrame([validity.kinematics(kps[v]) for v in man.video_id if v in kps])
    band = real.quantile([0.01, 0.99])
    kin = pd.DataFrame([{'seed': m['seed'], 'strategy': m['strategy'], 'identity': m['identity']['id'],
                         **validity.kinematics(keypoints.load(m['keypoints']))} for m in metas])
    out = (kin[band.columns] < band.loc[0.01]) | (kin[band.columns] > band.loc[0.99])
    kin['implausible'] = out.any(axis=1)
    df = df.merge(kin, on=['seed', 'strategy', 'identity'])
    df['factor'] = df.strategy.map(labels)
    new = df[df.identity != 'control']
    cols = {'n': ('video', 'count'), 'C1_keypoints': ('C1_keypoints', 'mean'), 'C2': ('C2', 'mean'),
            'C2_gloss': ('C2_gloss', 'mean'), 'C2_hands': ('C2_hands', 'mean'), 'implausible': ('implausible', 'mean')}
    for n in sut.enabled(cfg, keypoints=True):
        cols[f'C3_{n}'] = (f'C3_{n}', 'mean')
        cols[f'{n}_in_top3'] = (f'{n}_in_top3', 'mean')
        cols[f'valid_{n}'] = (f'valid_{n}', 'mean')
        new = new.assign(**{f'valid_plausible_{n}': new[f'valid_{n}'].astype(bool) & ~new['implausible']})
        cols[f'valid_plausible_{n}'] = (f'valid_plausible_{n}', 'mean')
    res = new.groupby('factor', sort=False).agg(**cols).round(3)
    per_measure = pd.concat([out, kin[['strategy', 'identity']]], axis=1)
    per_measure = per_measure[per_measure.identity != 'control'].groupby('strategy', sort=False)[list(band.columns)].mean()
    out_real = (real < band.loc[0.01]) | (real > band.loc[0.99])  # base rate: how often a real video falls outside
    per_measure.loc['real (reference)'] = out_real.mean()
    per_measure['any'] = list(kin[kin.identity != 'control'].groupby('strategy', sort=False)['implausible'].mean()) + [out_real.any(axis=1).mean()]
    return res, per_measure.round(2), df


def stage_sut_reference(cfg, man):
    """SUT accuracy on the original videos (seeds and gold standard): the baseline for C3."""
    if not sut.enabled(cfg):
        return pd.DataFrame()
    rows = []
    for r in tqdm(list(man[man.role.isin(['seed', 'gold_standard'])].itertuples()), desc='SUT on originals'):
        tk = sut.predict_all(cfg, r.path, cfg.folder('sut_cache'))
        row = {'video_id': r.video_id, 'role': r.role, 'gloss': r.gloss}
        for n, lst in tk.items():
            gl = [g for g, _ in lst]
            row[f'{n}_top1'] = bool(gl and gl[0] == r.gloss)
            row[f'{n}_top3'] = r.gloss in gl[:3]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.folder('evaluation') / 'sut_originals.csv', index=False)
    return df
