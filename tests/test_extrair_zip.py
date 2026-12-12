"""extrair_do_zip pega só as partições e os vídeos do manifesto que faltam, com ou sem pasta-raiz no zip."""
import zipfile

import pandas as pd

from mt4sl_val.amostra import extrair_do_zip


def test_extrai_so_o_necessario(tmp_path):
    zp = tmp_path / 'ASL_Citizen.zip'
    with zipfile.ZipFile(zp, 'w') as z:
        z.writestr('ASL_Citizen/splits/train.csv', 'a')
        z.writestr('ASL_Citizen/splits/test.csv', 'b')
        z.writestr('ASL_Citizen/videos/1-A.mp4', 'v1')
        z.writestr('ASL_Citizen/videos/2-B.mp4', 'v2')
    raiz = tmp_path / 'dados'
    cfg = {'pastas': {'asl_citizen': str(raiz)},
           'asl_citizen': {'videos': 'videos', 'splits': {'treino': 'splits/train.csv', 'teste': 'splits/test.csv'}}}
    assert extrair_do_zip(cfg, zp) == 2 and (raiz / 'splits/test.csv').read_text() == 'b'
    man = pd.DataFrame({'caminho': [str(raiz / 'videos/2-B.mp4')]})
    assert extrair_do_zip(cfg, zp, man) == 1 and (raiz / 'videos/2-B.mp4').read_text() == 'v2'
    assert not (raiz / 'videos/1-A.mp4').exists()
    assert extrair_do_zip(cfg, zp, man) == 0  # já extraído
