"""The colab profile overlays only what it declares and keeps the rest of config.yaml."""
from pathlib import Path

from mt4sl_val.util import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_colab_profile():
    base = load_config(ROOT / 'config.yaml', profile=None)
    col = load_config(ROOT / 'config.yaml', profile='colab')
    assert 'profile' not in base and col['profile'] == 'colab'
    assert col['sut']['stgcn']['conda_env'] is None and col['sut']['stgcn']['gpu'] == 0
    assert col['sut']['stgcn']['command_keypoints'] == base['sut']['stgcn']['command_keypoints']  # merged, not replaced
    assert col['validity']['vjepa']['gpu'] == 0 and col['validity']['vjepa']['model'] == base['validity']['vjepa']['model']
    assert col['validity']['novelty_quantile'] == base['validity']['novelty_quantile']
    assert col['colab']['asl_citizen_authorized'] is True
    assert col['paths']['work'] != base['paths']['work']  # workstation and Colab can run at the same time
