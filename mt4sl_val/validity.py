"""Seed validity filter (C1, C2, C3) with thresholds calibrated on the sample itself.

- C1 (novelty): distance to the nearest train video of the same gloss, in the space the SUT consumes: keypoints
  normalized by the shoulders (as the ST-GCN does) for keypoint models, V-JEPA 2 embeddings for pixel models. The
  threshold is a quantile of the novelty of held-out signers (gold standard): a synthetic seed must be as new as they are.
- C2 (preservation): DTW between generated and original seed on body-invariant features (relative movement and hand
  shape), below a quantile of the natural variation between different signers of the same gloss. A negative control
  (23/11/2026) showed this threshold alone accepts 96% of DIFFERENT-gloss pairs (AUC 0.75), so C2 also requires
  (a) the 1-NN by DTW over all references to have the same gloss (a SUT-independent recognizer) and (b) hands detected
  in at least `validity.hands_fraction` of the frames where the seed had them (DTW ignores frames without hands).
  Columns C2_dtw, C2_gloss and C2_hands keep each part.
- C3 (recognition): SUT top-1 equals the gloss.

Sentences (continuous signing): the manifest gloss is the space-separated gloss sequence, the SUT returns sequences
in its top-k and C3 requires the whole sentence. Increase `validity.c1_frames` for sentences (~32 per sign).
"""
from __future__ import annotations

import numpy as np

from . import keypoints as K

try:  # numba speeds up DTW when installed
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


# ------------------------------------------------------------------ DTW
def _costs(A, B, W):
    d = A[:, None, :] - B[None, :, :]
    m = np.isfinite(d)
    sq = np.where(m, d * d, 0.0) * W
    weight = (m * W).sum(-1)
    c = np.sqrt(sq.sum(-1) / np.where(weight > 0, weight, np.nan))
    return np.where(np.isfinite(c), c, 1.0)


def _dp_py(C):
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[n, m]


_dp = njit(cache=True)(_dp_py) if njit else _dp_py


def dtw(A, B, W=None):
    """DTW with weighted, NaN-tolerant Euclidean cost, normalized by (n + m)."""
    if len(A) == 0 or len(B) == 0:
        return np.nan
    W = np.ones(A.shape[1], np.float32) if W is None else W
    return float(_dp(_costs(A, B, W).astype(np.float64)) / (len(A) + len(B)))


# ------------------------------------------------------------------ representation spaces
def sign_features(d, fps):
    """Body-invariant features cropped to the active segment (used by C2)."""
    start, end = K.active_segment(d)
    f = K.features(d, fps)
    step = max(1, int(round(d['fps'] / fps)))
    return f[start // step: end // step + 1]


def keypoint_input(d, n=32):
    """Keypoints in the ASL Citizen ST-GCN input space, resampled to n frames of the active segment.

    As in ST-GCN/asl_citizen_dataset_pose.py: image-normalized coordinates centred on the shoulder midpoint and
    divided by the shoulder width (video means). Image position and size do not count as novelty.
    """
    from .perturbation import resample
    start, end = K.active_segment(d)
    sel = np.concatenate([d['pose'][:, [K.NOSE, 11, 12, 13, 14, 15, 16], :2], d['lh'][..., :2], d['rh'][..., :2]], axis=1)
    if d.get('_pixels'):
        sel = sel / np.array([d['w'], d['h']], np.float32)
    center = np.nanmean((sel[:, 1] + sel[:, 2]) / 2, axis=0)
    width = np.nanmean(np.linalg.norm(sel[:, 1] - sel[:, 2], axis=1))
    sel = ((sel - center) / width)[start:end + 1]
    return resample(sel, np.linspace(0, len(sel) - 1, n)).reshape(n, -1)


def input_distance(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return np.nan
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def cos_distance(a, b):
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _excursion(ang):
    """max - min of an angle (rad) over time, unwrapping 360-degree jumps; in degrees."""
    a = ang[np.isfinite(ang)]
    return float(np.degrees(np.ptp(np.unwrap(a)))) if len(a) > 1 else np.nan


def kinematics(d):
    """Movement extremes in the active segment, per arm, to check the perturbation stays humanly plausible.

    reach: largest wrist-neck distance; elevation: largest upper-arm angle from straight down (degrees);
    arm_swing / elbow_swing: excursion (max - min, degrees, unwrapped) of the upper-arm direction and of the elbow
    angle, which is what amplitude multiplies; speed: largest wrist speed. Distances in shoulder widths, speed in
    widths/s. Suffix _l / _r = left / right arm.
    """
    if not d.get('_pixels'):
        d = K.to_pixels(d)
    start, end = K.active_segment(d)
    z = d['pose'][start:end + 1, :, :2].astype(np.float64)
    width = np.nanmedian(np.linalg.norm(z[:, K.SHOULDER_L] - z[:, K.SHOULDER_R], axis=1))
    neck = (z[:, K.SHOULDER_L] + z[:, K.SHOULDER_R]) / 2
    r = {}
    for side, (o, c, p) in {'l': (K.SHOULDER_L, K.ELBOW_L, K.WRIST_L), 'r': (K.SHOULDER_R, K.ELBOW_R, K.WRIST_R)}.items():
        upper, fore = z[:, c] - z[:, o], z[:, p] - z[:, c]
        elbow = np.arctan2(upper[:, 0] * fore[:, 1] - upper[:, 1] * fore[:, 0], (upper * fore).sum(1))
        elev = np.degrees(np.arccos(np.clip(upper[:, 1] / np.linalg.norm(upper, axis=1), -1, 1)))  # image y grows downwards
        with np.errstate(all='ignore'):
            r[f'reach_{side}'] = np.nanmax(np.linalg.norm(z[:, p] - neck, axis=1)) / width
            r[f'elevation_{side}'] = np.nanmax(elev)
            r[f'arm_swing_{side}'] = _excursion(np.arctan2(upper[:, 1], upper[:, 0]))
            r[f'elbow_swing_{side}'] = _excursion(elbow)
            r[f'speed_{side}'] = np.nanmax(np.linalg.norm(np.diff(z[:, p], axis=0), axis=1)) * d['fps'] / width
    return r


# ------------------------------------------------------------------ thresholds
def compute_thresholds(man, kps, emb, cfg):
    """man: manifest; kps: video_id -> keypoints; emb: video_id -> embedding (or empty).

    Returns (thresholds, distributions, sign features, keypoint inputs).
    """
    fps = cfg['keypoints']['analysis_fps']
    vc = cfg['validity']
    refs = man[man.role.isin(['seed', 'train_reference'])]
    gold = man[man.role == 'gold_standard']
    sign = {v: sign_features(kps[v], fps) for v in man.video_id if v in kps}
    inp = {v: keypoint_input(kps[v], vc.get('c1_frames', 32)) for v in man.video_id if v in kps}

    natural, nov_kp_gold, nov_lat_gold, nov_kp_seen = [], [], [], []
    for g, rg in refs.groupby('gloss'):
        lst = [r for r in rg.itertuples() if r.video_id in sign]
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[i].participant != lst[j].participant:
                    natural.append(dtw(sign[lst[i].video_id], sign[lst[j].video_id], K.WEIGHTS))
        for r in lst:  # novelty of a seen video against the other train videos
            others = [inp[o.video_id] for o in lst if o.video_id != r.video_id]
            if others:
                nov_kp_seen.append(min(input_distance(inp[r.video_id], o) for o in others))
        for o in gold[gold.gloss == g].itertuples():
            if o.video_id in inp:
                nov_kp_gold.append(min(input_distance(inp[o.video_id], inp[r.video_id]) for r in lst))
            if emb and o.video_id in emb:
                nov_lat_gold.append(min(cos_distance(emb[o.video_id], emb[r.video_id]) for r in lst if r.video_id in emb))

    def q(x, qq):
        x = np.asarray([v for v in x if np.isfinite(v)])
        return float(np.quantile(x, qq)) if len(x) else np.nan

    lim = {'c2_preservation_max': q(natural, vc['preservation_quantile']),
           'c1_keypoints_min': q(nov_kp_gold, vc['novelty_quantile']),
           'c1_latent_min': q(nov_lat_gold, vc['novelty_quantile']) if nov_lat_gold else None,
           'n_natural_variation_pairs': len(natural), 'n_gold_standard': len(nov_kp_gold)}
    dist = {'natural_variation': natural, 'novelty_keypoints_gold': nov_kp_gold,
            'novelty_keypoints_seen': nov_kp_seen, 'novelty_latent_gold': nov_lat_gold}
    return lim, dist, sign, inp


# ------------------------------------------------------------------ evaluating one generated sample
def evaluate(generated, seed, gloss, man, sign, inp, emb, lim, kp_generated, emb_generated, fps, topk=None, n_c1=32):
    """Metrics and criteria for one generated sample. topk: {sut: [(gloss, score), ...]}."""
    refs = man[man.role.isin(['seed', 'train_reference'])]
    s_g = sign_features(kp_generated, fps)
    e_g = keypoint_input(kp_generated, n_c1)
    same = refs[refs.gloss == gloss]
    r = {'video': generated, 'seed': seed, 'gloss': gloss}
    r['d_preservation'] = dtw(s_g, sign[seed], K.WEIGHTS)
    best = {}  # SUT-independent recognizer: 1-NN by DTW over all references
    for ref in refs.itertuples():
        if ref.video_id in sign:
            dd = dtw(s_g, sign[ref.video_id], K.WEIGHTS)
            best[ref.gloss] = min(best.get(ref.gloss, np.inf), dd)
    r['nn_gloss'] = min(best, key=best.get) if best else None
    r['d_novelty_keypoints'] = min(input_distance(e_g, inp[v]) for v in same.video_id if v in inp)
    r['d_seed_keypoints'] = input_distance(e_g, inp[seed])
    if emb_generated is not None and emb:
        r['d_novelty_latent'] = min(cos_distance(emb_generated, emb[v]) for v in same.video_id if v in emb)
    else:
        r['d_novelty_latent'] = np.nan
    r['C1_keypoints'] = bool(r['d_novelty_keypoints'] >= lim['c1_keypoints_min'])
    r['C1_latent'] = bool(lim.get('c1_latent_min') is not None and np.isfinite(r['d_novelty_latent'])
                          and r['d_novelty_latent'] >= lim['c1_latent_min'])
    for sut, lst in (topk or {}).items():
        glosses = [g for g, _ in lst] if lst else []
        r[f'{sut}_top1'] = glosses[0] if glosses else None
        r[f'C3_{sut}'] = bool(glosses and glosses[0] == gloss)
        r[f'{sut}_in_top3'] = bool(gloss in glosses[:3])
    return r


def hand_rate(d):
    """Fraction of frames with at least one hand detected."""
    return float(np.mean(np.isfinite(d['lh'][:, 0, 0]) | np.isfinite(d['rh'][:, 0, 0])))


def compute_c2(df, kps, lim, cfg):
    """C2 = DTW <= threshold AND same-gloss nearest neighbour AND hands present; then recompute validity.

    Works on an evaluated df (needs d_preservation, nn_gloss, gloss, hands_detected and seed).
    """
    seed_hands = df['seed'].map(lambda s: hand_rate(kps[s]))
    df['C2_dtw'] = df['d_preservation'] <= lim['c2_preservation_max']
    df['C2_gloss'] = df['nn_gloss'] == df['gloss']
    df['C2_hands'] = df['hands_detected'] >= cfg['validity'].get('hands_fraction', 0.5) * seed_hands
    df['C2'] = df['C2_dtw'] & df['C2_gloss'] & df['C2_hands']
    return validity_per_sut(df, cfg)


def validity_per_sut(df, cfg):
    """Add 'valid_<sut>' columns combining the C1 of the right space, C2 and C3."""
    for name, s in cfg['sut'].items():
        if not s.get('enabled') or f'C3_{name}' not in df:
            continue
        if s['input'] == 'pixels':
            if df['d_novelty_latent'].isna().all():
                print(f'Warning: V-JEPA 2 disabled; for {name}, validity uses only C2 and C3 (no latent C1).')
                c1 = True
            else:
                c1 = df['C1_latent']
        else:
            c1 = df['C1_keypoints']
        c3 = df[f'C3_{name}']  # NaN where the SUT does not apply (e.g. I3D on the keypoint strategy)
        df[f'C3_{name}'] = c3.astype(float)
        df[f'{name}_in_top3'] = df[f'{name}_in_top3'].astype(float)
        df[f'valid_{name}'] = (c1 & df['C2'] & (c3 == 1)).astype(float).where(c3.notna())
    return df
