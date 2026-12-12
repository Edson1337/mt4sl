"""Synthetic signer identities on keypoints: body proportions, movement amplitude and rhythm.

The perturbation preserves the sign (same handshapes and movement sequence) and changes its execution, within the
natural variation between signers. Camera rotation and uniform speed are NOT part of an identity: they are MR3 and
MR5, and mixing them in would confound the results. Nothing here overlaps MR1-MR5 (lighting, noise, rotation, frame
rate, speed): frame rate and duration are the seed's, rhythm is non-uniform and amplitude rotates bones, not the frame.
Global scale and offset (camera) are zero in the config. Works for isolated signs and for sentences.
"""
from __future__ import annotations

import numpy as np

from .keypoints import (ELBOW_L, ELBOW_R, HIP_L, HIP_R, NOSE, SHOULDER_L, SHOULDER_R, WRIST_L, WRIST_R,
                        active_segment)

SECONDS_PER_CYCLE = 4.0  # the rhythm pattern repeats every ~4 s: one cycle in isolated signs, several in a sentence

# Kept only so the random draws stay identical to the feasibility run (appearance was used by the video generators).
_SKIN, _CLOTHES, _BACKGROUND = 6, 6, 4


def draw_identities(cfg, n=None, seed=None):
    """List of identities; the first one is always the control (no perturbation).

    The order of the random draws must not change: it reproduces the identities of the feasibility run.
    """
    c = cfg['identities']
    n = c['n_per_seed'] if n is None else n
    rng = np.random.default_rng(c['random_seed'] if seed is None else seed)
    fx = c['keypoint_perturbation']
    ids = [{'id': 'control', 'control': True, 'keypoints': None, 'rhythm': None, 'beta': None, 'appearance': None}]
    for i in range(n):
        u = lambda a: float(1 + rng.uniform(-a, a))
        kp = {'shoulder_width': u(fx['shoulder_width']), 'upper_arm': u(fx['upper_arm']), 'forearm': u(fx['forearm']),
              'hand': u(fx['hand']), 'head': u(fx['head']), 'global_scale': u(fx['global_scale']),
              'dx': float(rng.uniform(-1, 1) * fx['offset']),
              'dy': float(rng.uniform(-1, 1) * fx['offset'])}
        rhythm = {'c': float(rng.uniform(0.5, 1.0) * c['rhythm']['amplitude'] * rng.choice([-1, 1])),
                  'k': int(rng.integers(1, 3))}
        b = c['smplx_beta']
        beta = np.clip(rng.normal(0, b['std'], b['n_components']), -b['limit'], b['limit']).round(3).tolist()
        appearance = {'index': i, 'skin': int(rng.integers(_SKIN)), 'clothes': int(rng.integers(_CLOTHES)),
                      'background': int(rng.integers(_BACKGROUND))}
        ids.append({'id': f'id{i + 1:02d}', 'control': False, 'keypoints': kp, 'rhythm': rhythm, 'beta': beta,
                    'appearance': appearance})
    # separate stream so adding amplitude did not change the identities drawn before it
    rng_a = np.random.default_rng([c['random_seed'] if seed is None else seed, 1])
    for ident in ids[1:]:
        ident['keypoints']['amplitude'] = float(1 + rng_a.uniform(-1, 1) * fx.get('amplitude', 0.0))
    return ids


PROPORTIONS = ('shoulder_width', 'upper_arm', 'forearm', 'hand', 'head')


def component_factors(f):
    """A number applies to all three components; or a dict with 'proportions', 'amplitude', 'rhythm' (missing = 1)."""
    if isinstance(f, dict):
        return {k: float(f.get(k, 1)) for k in ('proportions', 'amplitude', 'rhythm')}
    return dict.fromkeys(('proportions', 'amplitude', 'rhythm'), float(f))


def scale_identity(ident, f):
    """Same identity with its deviations multiplied (see component_factors); the control is unchanged. Used by the sweep."""
    if ident.get('control'):
        return ident
    fc = component_factors(f)
    q = {k: (1 + (v - 1) * fc['proportions'] if k in PROPORTIONS else v) for k, v in ident['keypoints'].items()}
    q['amplitude'] = 1 + (ident['keypoints'].get('amplitude', 1.0) - 1) * fc['amplitude']
    r = dict(ident['rhythm'], c=float(np.clip(ident['rhythm']['c'] * fc['rhythm'], -0.9, 0.9)))  # |c| < 1 keeps time monotonic
    return {**ident, 'keypoints': q, 'rhythm': r}


# ------------------------------------------------------------------ rhythm
def time_map(T, rhythm, fps=None):
    """tau(i) in [0, T-1], monotonic, tau(0)=0 and tau(T-1)=T-1 (duration preserved).

    With fps, the number of cycles grows with duration, so each sign of a sentence gets its own rhythm.
    Monotonic: dtau/di = 1 + c*cos(pi*k*u) > 0 for |c| < 1, for any k.
    """
    i = np.arange(T, dtype=np.float64)
    if not rhythm or T < 3:
        return i
    u = i / (T - 1)
    k, c = rhythm['k'], rhythm['c']
    if fps:
        k *= max(1, round(T / fps / SECONDS_PER_CYCLE))
    return i + c * np.sin(np.pi * k * u) * (T - 1) / (np.pi * k)


def resample(arr, tau):
    """Linear interpolation in time, NaN tolerant (uses the valid neighbour when one side is missing)."""
    T = arr.shape[0]
    i0 = np.clip(np.floor(tau).astype(int), 0, T - 1)
    i1 = np.clip(i0 + 1, 0, T - 1)
    w = (tau - i0).reshape((-1,) + (1,) * (arr.ndim - 1)).astype(arr.dtype)
    a, b = arr[i0], arr[i1]
    out = a * (1 - w) + b * w
    out = np.where(np.isnan(a), b, out)
    out = np.where(np.isnan(b), a, out)
    return out


# ------------------------------------------------------------------ proportions and amplitude (2D keypoints in pixels)
def _arm_amplitude(pose, a, start, end, ramp=5):
    """Change the size of the arm movement without changing bone lengths.

    The angular deviation of each bone (upper arm, forearm) from its mean direction in the active segment is
    multiplied by a. Rest is untouched, with a `ramp`-frame ramp at the edges. Changes pose in place and returns, per
    wrist, the per-frame forearm rotation, so the hand turns with it (hand orientation relative to the forearm is kept).
    """
    T = len(pose)
    t = np.arange(T)
    w = np.clip(np.minimum(t - start, end - t) / ramp, 0, 1)
    z = pose[..., 0] + 1j * pose[..., 1]
    turns = {}
    for o, c_, p_ in ((SHOULDER_L, ELBOW_L, WRIST_L), (SHOULDER_R, ELBOW_R, WRIST_R)):
        new_start = z[:, o]
        bones = [(b_, z[:, b_] - z[:, a_]) for a_, b_ in ((o, c_), (c_, p_))]  # vectors before rotating
        for b_, v in bones:
            u = v / np.abs(v)
            m = np.nanmean(u[start:end + 1])
            turn = (a - 1) * w * np.angle(u * np.conj(m / np.abs(m)))
            z[:, b_] = new_start + v * np.exp(1j * turn)
            new_start = z[:, b_]
        turns[p_] = np.nan_to_num(turn)
    pose[..., 0], pose[..., 1] = z.real, z.imag
    return turns


def perturb_keypoints(p, ident):
    """Apply the identity to keypoints in pixels; returns a new dict."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    if ident.get('control') or not ident.get('keypoints'):
        return out
    q = ident['keypoints']
    pose, lh, rh, face = out['pose'], out['lh'], out['rh'], out['face']
    xy = slice(0, 2)
    P = pose[..., xy].copy()
    neck = (P[:, SHOULDER_L] + P[:, SHOULDER_R]) / 2

    new = P.copy()
    for o in (SHOULDER_L, SHOULDER_R):
        new[:, o] = neck + (P[:, o] - neck) * q['shoulder_width']
    for o, c_, p_ in ((SHOULDER_L, ELBOW_L, WRIST_L), (SHOULDER_R, ELBOW_R, WRIST_R)):
        new[:, c_] = new[:, o] + (P[:, c_] - P[:, o]) * q['upper_arm']
        new[:, p_] = new[:, c_] + (P[:, p_] - P[:, c_]) * q['forearm']
    turns = {}
    if q.get('amplitude', 1.0) != 1.0:
        start, end = active_segment(p)
        turns = _arm_amplitude(new, q['amplitude'], start, end)
    for hp in (HIP_L, HIP_R):
        new[:, hp, 0] = neck[:, 0] + (P[:, hp, 0] - neck[:, 0]) * q['shoulder_width']
    nose = P[:, NOSE]  # head: scaled around the nose, attached to the neck
    for j in range(0, 11):
        new[:, j] = nose + (P[:, j] - nose) * q['head']
    f = face[..., xy]
    face[..., xy] = nose[:, None] + (f - nose[:, None]) * q['head']
    face[..., 2] *= q['head']
    # hands follow the new wrist and are resized around their own wrist
    for hand, wrist, fingers in ((lh, WRIST_L, (17, 19, 21)), (rh, WRIST_R, (18, 20, 22))):
        delta = new[:, wrist] - P[:, wrist]
        base = hand[:, 0:1, xy]
        rel = (hand[..., xy] - base) * q['hand']
        g = turns.get(wrist, np.zeros(len(hand)))[:, None]
        rel = np.stack([rel[..., 0] * np.cos(g) - rel[..., 1] * np.sin(g), rel[..., 0] * np.sin(g) + rel[..., 1] * np.cos(g)], -1)
        hand[..., xy] = base + delta[:, None] + rel
        hand[..., 2] *= q['hand']
        for d_ in fingers:
            new[:, d_] = P[:, d_] + delta
    pose[..., xy] = new

    # global scale (camera distance) and signing-space offset; zero in the config (camera changes belong to MR3)
    center = np.nanmedian(neck, axis=0)
    width = np.nanmedian(np.linalg.norm(P[:, SHOULDER_L] - P[:, SHOULDER_R], axis=1))
    offset = np.array([q['dx'], q['dy']]) * width
    for arr in (pose, lh, rh, face):
        arr[..., xy] = center + (arr[..., xy] - center) * q['global_scale'] + offset
        arr[..., 2] *= q['global_scale']
    return out


def apply_rhythm(p, ident):
    out = dict(p)
    if ident.get('control') or not ident.get('rhythm'):
        return out
    tau = time_map(p['pose'].shape[0], ident['rhythm'], p.get('fps'))
    for k in ('pose', 'lh', 'rh', 'face'):
        out[k] = resample(p[k], tau)
    return out


def new_identity_keypoints(p, ident):
    """Proportions, amplitude and rhythm: the keypoint perturbation strategy."""
    return apply_rhythm(perturb_keypoints(p, ident), ident)
