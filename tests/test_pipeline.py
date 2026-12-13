"""A6-A8 of the test harness with a fake SUT (no MediaPipe, no data)."""
import numpy as np
import pandas as pd

from mt4sl_val import keypoints as K
from mt4sl_val import pipeline


def _npz(path, n=20):
    rng = np.random.default_rng(0)
    d = {k: rng.uniform(0.3, 0.7, (n, m, c)).astype(np.float32)
         for k, m, c in (('pose', 33, 4), ('lh', 21, 3), ('rh', 21, 3), ('face', 478, 3))}
    np.savez_compressed(path, **d, w=60, h=40, fps=30.0)
    return path


def test_run_mrs_and_summary(tmp_path):
    seeds = [(f's{i}', _npz(tmp_path / f's{i}.npz')) for i in range(2)]
    # fake SUT sensitive to the number of frames only: MR5 changes it, MR4 (sample-and-hold) does not
    predict = lambda p: [('A' if len(K.load(p)['pose']) == 20 else 'D', 0.6), ('B', 0.3), ('C', 0.1)]  # noqa: E731
    v = pipeline.run_mrs(seeds, predict, pipeline._keypoint_follow_up, lambda p, k: predict(p), tmp_path / 'fu', 'keypoints')
    assert len(v) == 2 * (5 + 3 + 3 + 3 + 3) and 'MR1' not in set(v.mr)  # MR1 does not apply to keypoints
    assert (v[v.mr.isin(['MR0', 'MR2', 'MR3', 'MR4'])].verdict == 'kept').all()
    assert (v[v.mr == 'MR5'].verdict == 'strong').all()
    s = pipeline.summarize(v).set_index('mr')
    assert s.loc['MR5', 'effective'].all() and not s.loc[['MR0', 'MR4'], 'effective'].any()
    assert (tmp_path / 'fu' / 's0' / 'MR3_15.npz').exists()


def test_effective_means_above_mr0_noise():
    v = pd.DataFrame({'seed': ['a', 'b'] * 2, 'mr': ['MR0'] * 2 + ['MR2'] * 2, 'level': [1, 1, 5, 5],
                      'verdict': ['weak', 'kept', 'weak', 'kept']})
    assert not pipeline.summarize(v).set_index('mr').loc['MR2', 'effective']  # same rate as the noise


def test_register_adapter_and_rejection_reason():
    cfg = {'sut': {'i3d': {'enabled': True}, 'stgcn': {'enabled': True}}}
    pipeline.register_adapter(cfg, 'x', '/tmp/adapter.py', 'keypoints')
    assert [n for n, s in cfg['sut'].items() if s['enabled']] == ['x']
    assert 'predict_keypoints {keypoints} {output}' in cfg['sut']['x']['command_keypoints']
    ok = {'C1_keypoints': True, 'C2_dtw': True, 'C2_gloss': True, 'C2_hands': True, 'implausible': False, 'C3_x': 1.0}
    assert pipeline.rejection_reason(ok, 'x') is None
    assert pipeline.rejection_reason({**ok, 'C2_gloss': False}, 'x') == 'C2b'
    assert pipeline.rejection_reason({**ok, 'implausible': True}, 'x') == 'C2d'
    assert pipeline.rejection_reason({**ok, 'C3_x': 0.0}, 'x') == 'C3'


def test_video_follow_up_round_trip(tmp_path):
    import shutil
    import pytest
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg not installed')
    from mt4sl_val.util import read_video, write_video
    frames = [np.full((40, 60, 3), 30 * i, np.uint8) for i in range(8)]
    src = write_video(frames, tmp_path / 'src.mp4', 30.0)
    out = pipeline._video_follow_up(src, 'MR5', 1.5, tmp_path / 'f' / 'MR5_1.5.mp4')
    got, fps = read_video(out)
    assert len(got) == 5 and abs(fps - 30) < 0.1 and got[0].shape == (40, 60, 3)


def test_adapter_samples_round_robin_over_glosses(tmp_path):
    from mt4sl_val.util import Config
    cfg = Config({'paths': {'work': str(tmp_path)}, 'keypoints': {'mediapipe_complexity': 2}})
    man = pd.DataFrame({'video_id': [f'v{i}' for i in range(6)], 'gloss': ['A', 'A', 'A', 'B', 'B', 'C'],
                        'role': ['seed', 'train_reference', 'gold_standard', 'seed', 'train_reference', 'seed'],
                        'path': [f'/x/v{i}.mp4' for i in range(6)], 'exists': True})
    calls = []
    s = pipeline.adapter_samples(cfg, man, n=4, extract=lambda v, o: calls.append(v) or o.write_text('k'))
    assert [g for _, g, _ in s] == ['A', 'B', 'C', 'A'] and '/x/v2.mp4' not in calls  # no gold standard
    pipeline.adapter_samples(cfg, man, n=4, extract=lambda v, o: calls.append(v))
    assert len(calls) == 4  # cached
