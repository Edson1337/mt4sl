"""extract_from_zip takes only the splits and the missing manifest videos, with or without a root folder in the zip."""
import zipfile

import pandas as pd

from mt4sl_val.sample import extract_from_zip


def test_extracts_only_what_is_needed(tmp_path):
    zp = tmp_path / 'ASL_Citizen.zip'
    with zipfile.ZipFile(zp, 'w') as z:
        z.writestr('ASL_Citizen/splits/train.csv', 'a')
        z.writestr('ASL_Citizen/splits/test.csv', 'b')
        z.writestr('ASL_Citizen/videos/1-A.mp4', 'v1')
        z.writestr('ASL_Citizen/videos/2-B.mp4', 'v2')
    root = tmp_path / 'data'
    cfg = {'paths': {'asl_citizen': str(root)},
           'asl_citizen': {'videos': 'videos', 'splits': {'train': 'splits/train.csv', 'test': 'splits/test.csv'}}}
    assert extract_from_zip(cfg, zp) == 2 and (root / 'splits/test.csv').read_text() == 'b'
    man = pd.DataFrame({'path': [str(root / 'videos/2-B.mp4')]})
    assert extract_from_zip(cfg, zp, man) == 1 and (root / 'videos/2-B.mp4').read_text() == 'v2'
    assert not (root / 'videos/1-A.mp4').exists()
    assert extract_from_zip(cfg, zp, man) == 0  # already extracted
