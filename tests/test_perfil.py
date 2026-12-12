"""O perfil colab sobrepõe só o que declara e mantém o resto do config.yaml."""
from pathlib import Path

from mt4sl_val.util import carregar_config

RAIZ = Path(__file__).resolve().parents[1]


def test_perfil_colab():
    base = carregar_config(RAIZ / 'config.yaml', perfil=None)
    col = carregar_config(RAIZ / 'config.yaml', perfil='colab')
    assert 'perfil' not in base and col['perfil'] == 'colab'
    assert col['sut']['stgcn']['ambiente_conda'] is None and col['sut']['stgcn']['gpu'] == 0
    assert col['sut']['stgcn']['comando_pontos'] == base['sut']['stgcn']['comando_pontos']  # mesclado, não trocado
    assert col['filtro']['vjepa']['gpu'] == 0 and col['filtro']['vjepa']['modelo'] == base['filtro']['vjepa']['modelo']
    assert col['filtro']['quantil_novidade'] == base['filtro']['quantil_novidade']
    assert not col['smplx']['ativo'] and col['colab']['asl_citizen_autorizado'] is True
    assert col['pastas']['trabalho'] != base['pastas']['trabalho']  # workstation e Colab podem rodar juntos
