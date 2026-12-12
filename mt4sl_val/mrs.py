"""Metamorphic relations (A6): follow-up transformations of a video (pixels) or of its keypoints.

MR1-MR3 reuse the exploratory code (libras-animations-generator/metamorphic_videos.py). MR4 and MR5 were rewritten
(12/12/2026): the old versions kept state between videos in function attributes, MR4 was random without a seed, and
MR5 shrank the duration by factor^2.

- MR0 repetition: identity (the pipeline runs it several times; it measures the SUT's own noise).
- MR1 brightness: V channel (HSV) times a factor. Video only.
- MR2 noise: Gaussian on pixels (sigma in grey levels) / jitter on keypoints (fraction of the shoulder width).
- MR3 rotation: about the image centre, in degrees; keypoints use the same matrix as the image.
- MR4 frame rate: sample-and-hold at `rate` of the original rate. Frame count and fps are kept, so it differs from MR5
  for SUTs that read frames by index (what a low-fps camera looks like at the original fps).
- MR5 speed: uniform temporal resampling to n/factor frames at the original fps (both directions).
Every transformation is deterministic (fixed seed) and never changes its input.
"""
from __future__ import annotations

import numpy as np

from . import keypoints as K

CATALOG = {
    'MR0': (1, 2, 3, 4, 5),            # run index
    'MR1': (0.7, 0.85, 1.3),
    'MR2': {'pixels': (5, 10, 20), 'keypoints': (0.005, 0.01, 0.02)},
    'MR3': (5, 10, 15),
    'MR4': (2 / 3, 1 / 2, 1 / 3),
    'MR5': (0.75, 1.25, 1.5),
}


# ------------------------------------------------------------------ time (shared by video and keypoints)
def hold_indices(n, rate):
    """MR4: for each output frame, the source frame shown when only `rate` of the frames are captured."""
    t = np.arange(n)
    return np.minimum(np.floor(np.floor(t * rate + 1e-9) / rate + 1e-9).astype(int), n - 1)


def speed_times(n, factor):
    """MR5: fractional source times at the original fps for a video played `factor` times faster."""
    return np.arange(0, n - 1 + 1e-9, factor)


# ------------------------------------------------------------------ video
def _rotation_matrix(w, h, degrees):
    import cv2
    return cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)


def video(frames, mr, level, seed=0):
    """Follow-up frames (list of RGB uint8) for one MR and level."""
    import cv2
    frames = list(frames)
    if mr == 'MR0':
        return [f.copy() for f in frames]
    if mr == 'MR1':
        out = []
        for f in frames:  # float HSV: the uint8 round trip alone moves colours by up to 5 grey levels
            hsv = cv2.cvtColor(f.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
            hsv[..., 2] = np.clip(hsv[..., 2] * level, 0, 1)
            out.append(np.clip(np.round(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * 255), 0, 255).astype(np.uint8))
        return out
    if mr == 'MR2':
        rng = np.random.default_rng(seed)
        return [np.clip(f + rng.normal(0, level, f.shape), 0, 255).astype(np.uint8) for f in frames]
    if mr == 'MR3':
        h, w = frames[0].shape[:2]
        M = _rotation_matrix(w, h, level)
        return [cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for f in frames]
    if mr == 'MR4':
        return [frames[i].copy() for i in hold_indices(len(frames), level)]
    if mr == 'MR5':
        # nearest frame, not blending: blending two frames creates ghost hands that no camera produces
        return [frames[int(round(t))].copy() for t in speed_times(len(frames), level)]
    raise ValueError(f'unknown MR {mr}')


# ------------------------------------------------------------------ keypoints (normalized .npz format)
_PARTS = ('pose', 'lh', 'rh', 'face')


def keypoints(d, mr, level, seed=0):
    """Follow-up keypoints for one MR and level (MR1 does not apply: there are no pixels)."""
    if mr == 'MR1':
        raise ValueError('MR1 (brightness) only applies to video')
    p = K.to_pixels(d)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    if mr == 'MR2':
        width = np.nanmedian(np.linalg.norm(p['pose'][:, K.SHOULDER_L, :2] - p['pose'][:, K.SHOULDER_R, :2], axis=1))
        rng = np.random.default_rng(seed)
        for k in _PARTS:
            out[k][..., :2] += rng.normal(0, level * width, out[k][..., :2].shape).astype(np.float32)
    elif mr == 'MR3':
        M = _rotation_matrix(p['w'], p['h'], level).astype(np.float32)
        for k in _PARTS:
            xy = out[k][..., :2]
            out[k][..., :2] = xy @ M[:, :2].T + M[:, 2]
    elif mr == 'MR4':
        idx = hold_indices(len(p['pose']), level)
        for k in _PARTS:
            out[k] = out[k][idx]
    elif mr == 'MR5':
        # nearest frame, as in the video path; interpolating would fill in hands MediaPipe never detected
        idx = np.round(speed_times(len(p['pose']), level)).astype(int)
        for k in _PARTS:
            out[k] = out[k][idx]
    elif mr != 'MR0':
        raise ValueError(f'unknown MR {mr}')
    return K.from_pixels(out)
