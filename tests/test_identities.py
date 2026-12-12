"""2x ranges with the same draws must equal the 1x identities scaled by 2 (what the sweep calibrated)."""
import copy
from pathlib import Path

from mt4sl_val.perturbation import draw_identities, scale_identity
from mt4sl_val.util import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_2x_config_matches_scaled_1x():
    cfg2 = load_config(ROOT / 'config.yaml')
    cfg1 = copy.deepcopy(cfg2)
    for k in ('shoulder_width', 'upper_arm', 'forearm', 'hand', 'head', 'amplitude'):
        cfg1['identities']['keypoint_perturbation'][k] /= 2
    cfg1['identities']['rhythm']['amplitude'] /= 2
    for a, b in zip(draw_identities(cfg2)[1:], [scale_identity(i, 2) for i in draw_identities(cfg1)[1:]]):
        for k, v in a['keypoints'].items():
            assert abs(v - b['keypoints'][k]) < 1e-9, k
        assert abs(a['rhythm']['c'] - b['rhythm']['c']) < 1e-9 and a['rhythm']['k'] == b['rhythm']['k']
