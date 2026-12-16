"""Keypoint extraction (MediaPipe Holistic) and body-invariant features for DTW."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# MediaPipe Pose indices
NOSE, SHOULDER_L, SHOULDER_R, ELBOW_L, ELBOW_R, WRIST_L, WRIST_R, HIP_L, HIP_R = 0, 11, 12, 13, 14, 15, 16, 23, 24
# finger chains in the 21-point hand (same order in MediaPipe and OpenPose)
_FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]


# ------------------------------------------------------------------ extraction
def extract(video, output=None, complexity=2, frames=None, static=False):
    """Run MediaPipe Holistic on every frame. Normalized coordinates in [0, 1]; NaN when missing."""
    import mediapipe as mp
    from .util import read_video
    if frames is None:
        frames, fps = read_video(video)
    else:
        fps = 30.0
    h, w = frames[0].shape[:2]
    T = len(frames)
    pose = np.full((T, 33, 4), np.nan, np.float32)
    lh = np.full((T, 21, 3), np.nan, np.float32)
    rh = np.full((T, 21, 3), np.nan, np.float32)
    face = np.full((T, 478, 3), np.nan, np.float32)
    with mp.solutions.holistic.Holistic(static_image_mode=static, model_complexity=complexity,
                                        refine_face_landmarks=True) as hol:
        for t, q in enumerate(frames):
            r = hol.process(q)
            if r.pose_landmarks:
                pose[t] = [(p.x, p.y, p.z, p.visibility) for p in r.pose_landmarks.landmark]
            if r.left_hand_landmarks:
                lh[t] = [(p.x, p.y, p.z) for p in r.left_hand_landmarks.landmark]
            if r.right_hand_landmarks:
                rh[t] = [(p.x, p.y, p.z) for p in r.right_hand_landmarks.landmark]
            if r.face_landmarks:
                n = len(r.face_landmarks.landmark)
                face[t, :n] = [(p.x, p.y, p.z) for p in r.face_landmarks.landmark]
    data = dict(pose=pose, lh=lh, rh=rh, face=face, w=w, h=h, fps=fps)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(output).with_suffix('.tmp.npz')  # atomic: an interrupted run never leaves a truncated .npz
        np.savez_compressed(tmp, **data)
        tmp.replace(output)
    return data


def load(path):
    d = np.load(path)
    return {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}


def to_pixels(d):
    """Copy of the keypoints in pixels (x*w, y*h; z scaled by the width)."""
    e = np.array([d['w'], d['h'], d['w']], np.float32)
    out = dict(d)
    out['pose'] = d['pose'].copy()
    out['pose'][..., :3] *= e
    for k in ('lh', 'rh', 'face'):
        out[k] = d[k] * e
    out['_pixels'] = True
    return out


def from_pixels(p):
    """Inverse of to_pixels: back to MediaPipe normalized coordinates (the .npz format)."""
    e = np.array([p['w'], p['h'], p['w']], np.float32)
    out = {k: v for k, v in p.items() if k != '_pixels'}
    out['pose'] = p['pose'].copy()
    out['pose'][..., :3] /= e
    for k in ('lh', 'rh', 'face'):
        out[k] = p[k] / e
    return out


# ------------------------------------------------------------------ DTW features
def _angle(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1 * v2, axis=-1) / np.where(n > 0, n, np.nan)
    return np.arccos(np.clip(cos, -1, 1))


def _hand(m):
    """15 joint angles (rad/pi) and the palm normal (3) per frame; NaN if the hand was not detected."""
    ang = []
    for ch in _FINGERS:
        for k in range(1, 4):
            ang.append(_angle(m[:, ch[k - 1]], m[:, ch[k]], m[:, ch[k + 1]]) / np.pi)
    ang = np.stack(ang, axis=1)
    n = np.cross(m[:, 5] - m[:, 0], m[:, 17] - m[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return np.concatenate([ang, n], axis=1)


def features(d, target_fps=15):
    """Per-frame vector: elbows and wrists relative to the neck (scale = shoulder width) + hand shape.

    Independent of body proportions and image position: only movement and hand shape.
    """
    p = d if d.get('_pixels') else to_pixels(d)
    pose = p['pose'][..., :2]
    neck = (pose[:, SHOULDER_L] + pose[:, SHOULDER_R]) / 2
    width = np.nanmedian(np.linalg.norm(pose[:, SHOULDER_L] - pose[:, SHOULDER_R], axis=1))
    width = width if np.isfinite(width) and width > 0 else 1.0
    pos = np.concatenate([(pose[:, j] - neck) / width for j in (ELBOW_L, ELBOW_R, WRIST_L, WRIST_R)], axis=1)
    feat = np.concatenate([pos, _hand(p['lh']), _hand(p['rh'])], axis=1).astype(np.float32)
    step = max(1, int(round(d['fps'] / target_fps)))
    return feat[::step]


WEIGHTS = np.array([1.0] * 8 + ([1.0] * 15 + [0.5] * 3) * 2, np.float32)


def active_segment(d, margin=3, threshold=1.4):
    """First and last frame in which a hand is above rest (wrist near the upper torso)."""
    p = d if d.get('_pixels') else to_pixels(d)
    pose = p['pose'][..., :2]
    neck = (pose[:, SHOULDER_L] + pose[:, SHOULDER_R]) / 2
    width = np.nanmedian(np.linalg.norm(pose[:, SHOULDER_L] - pose[:, SHOULDER_R], axis=1)) or 1.0
    height = np.stack([(pose[:, WRIST_L, 1] - neck[:, 1]) / width, (pose[:, WRIST_R, 1] - neck[:, 1]) / width], 1)
    return _segment(np.nanmin(height, axis=1), margin, threshold)


def _segment(height, margin=3, threshold=1.4, rise=0.35, min_rest=1.0):
    """Active segment from the height of the highest wrist (in shoulder widths below the shoulders).

    Rest is the 90th percentile of the curve: in ASL Citizen hands rest on the table or lap, at 1.1-1.3, below the
    fixed threshold. Active = wrist at least `rise` above rest (and above `threshold`).
    """
    T = len(height)
    rest = np.nanpercentile(height, 90) if np.isfinite(height).any() else np.nan
    if not np.isfinite(rest) or rest < min_rest:  # no visible rest: the whole video is signing
        return 0, T - 1
    idx = np.where(height < min(threshold, rest - rise))[0]
    if len(idx) == 0:
        return 0, T - 1
    return int(max(0, idx[0] - margin)), int(min(T - 1, idx[-1] + margin))
