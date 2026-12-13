"""Properties of the metamorphic relations and of the N1 oracle (no GPU, no data)."""
import numpy as np
import pytest

from mt4sl_val import mrs, oracle


def _frames(n=12, h=40, w=60):
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n)]


def _kps(n=12):
    rng = np.random.default_rng(1)
    d = {k: rng.uniform(0.3, 0.7, (n, m, c)).astype(np.float32)
         for k, m, c in (('pose', 33, 4), ('lh', 21, 3), ('rh', 21, 3), ('face', 478, 3))}
    if n > 3:
        d['lh'][3] = np.nan  # a missing hand must stay missing
    return {**d, 'w': 60, 'h': 40, 'fps': 30.0}


@pytest.mark.parametrize('mr,level', [('MR0', 1), ('MR1', 1.0), ('MR3', 0), ('MR4', 1), ('MR5', 1)])
def test_neutral_levels_are_identity_on_video(mr, level):
    f = _frames()
    out = mrs.video(f, mr, level)
    assert len(out) == len(f)
    assert max(int(np.abs(a.astype(int) - b).max()) for a, b in zip(out, f)) <= (1 if mr == 'MR1' else 0)


@pytest.mark.parametrize('mr,level', [('MR0', 1), ('MR2', 0), ('MR3', 0), ('MR4', 1), ('MR5', 1)])
def test_neutral_levels_are_identity_on_keypoints(mr, level):
    d = _kps()
    out = mrs.keypoints(d, mr, level)
    for k in ('pose', 'lh', 'rh', 'face'):
        np.testing.assert_allclose(out[k], d[k], atol=1e-5, equal_nan=True)


def test_inputs_are_not_modified():
    f, d = _frames(), _kps()
    f0, lh0 = [x.copy() for x in f], d['lh'].copy()
    mrs.video(f, 'MR2', 10)
    mrs.keypoints(d, 'MR3', 15)
    assert all(np.array_equal(a, b) for a, b in zip(f, f0))
    np.testing.assert_array_equal(d['lh'], lh0)


def test_noise_is_deterministic_and_nan_stays_nan():
    f, d = _frames(), _kps()
    assert all(np.array_equal(a, b) for a, b in zip(mrs.video(f, 'MR2', 10, seed=3), mrs.video(f, 'MR2', 10, seed=3)))
    out = mrs.keypoints(d, 'MR2', 0.02, seed=3)
    assert np.isnan(out['lh'][3]).all() and np.isfinite(out['lh'][4]).all()
    slow = mrs.keypoints(d, 'MR5', 0.75)  # no hand invented around the missing frame
    assert np.isnan(slow['lh'][:, 0, 0]).sum() >= 1


def test_mr4_holds_frames_and_keeps_count():
    assert list(mrs.hold_indices(6, 1 / 2)) == [0, 0, 2, 2, 4, 4]
    assert list(mrs.hold_indices(6, 2 / 3)) == [0, 0, 1, 3, 3, 4]
    assert list(mrs.hold_indices(6, 1 / 3)) == [0, 0, 0, 3, 3, 3]
    assert len(mrs.keypoints(_kps(), 'MR4', 1 / 3)['pose']) == 12


def test_mr5_changes_length_both_ways():
    n = 31
    assert len(mrs.speed_times(n, 1.5)) == 21 and len(mrs.speed_times(n, 0.75)) == 41
    assert len(mrs.video(_frames(n), 'MR5', 1.25)) == len(mrs.speed_times(n, 1.25))


def test_keypoint_rotation_matches_image_rotation():
    h, w, x, y = 40, 60, 45, 12
    f = np.zeros((h, w, 3), np.uint8)
    f[y, x] = 255
    img = mrs.video([f], 'MR3', 15)[0][..., 0].astype(float)
    cy, cx = np.unravel_index(np.argmax(img), img.shape)
    d = _kps(1)
    d['pose'][0, 0, :2] = (x / w, y / h)
    p = mrs.keypoints(d, 'MR3', 15)['pose'][0, 0, :2] * (w, h)
    assert abs(p[0] - cx) <= 1 and abs(p[1] - cy) <= 1


def test_mr1_does_not_apply_to_keypoints():
    with pytest.raises(ValueError):
        mrs.keypoints(_kps(), 'MR1', 0.7)


def test_n1_oracle():
    src = [('A', 0.9), ('B', 0.05), ('C', 0.01)]
    assert oracle.n1(src, [('A', 0.5), ('B', 0.3), ('C', 0.1)]) == 'kept'
    assert oracle.n1(src, [('B', 0.5), ('C', 0.3), ('A', 0.1)]) == 'weak'
    assert oracle.n1(src, [('B', 0.5), ('C', 0.3), ('D', 0.1), ('A', 0.05)]) == 'strong'
    assert oracle.n1(src, [('B', 1.0)]) == 'violated' and oracle.n1([('A', 1.0)], [('A', 1.0)]) == 'kept'
    assert oracle.COMPARATORS['N1'] is oracle.n1
