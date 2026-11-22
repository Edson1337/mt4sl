"""Completa o hamer.pkl do DexAvatar: quadros sem as mãos exigidas recebem a detecção do quadro válido mais próximo.

O data_parser do DexAvatar supõe duas mãos em todo quadro de sinal de duas mãos (classe '~0') e quebra com
IndexError quando o HaMeR perde uma delas. Roda no ambiente dexavatar, porque o pickle guarda tensores do torch.
Uso: python hamer_completar.py <hamer.pkl> <pasta_imagens> <classe>
"""
import pickle
import sys
from pathlib import Path


def mais_proximo(validos, n):
    """Para cada índice 0..n-1, o índice válido mais próximo (empate: o anterior)."""
    if not validos:
        raise ValueError('nenhum quadro válido')
    return [min(validos, key=lambda v: (abs(v - i), v)) for i in range(n)]


def valido(entrada, duas_maos):
    if entrada is None:
        return False
    lados = [int(x) for x in entrada[3]]
    return sorted(lados) == [0, 1] if duas_maos else len(lados) >= 1


def main(pkl, pasta_imagens, classe):
    with open(pkl, 'rb') as f:
        d = pickle.load(f)
    nomes = sorted(p.name for p in Path(pasta_imagens).glob('*.png'))
    duas = classe != '0'
    ok = [i for i, n in enumerate(nomes) if valido(d.get(n), duas)]
    if not ok:
        sys.exit(f'O HaMeR não encontrou {"as duas mãos" if duas else "a mão"} em nenhum quadro.')
    alvo = mais_proximo(ok, len(nomes))
    trocados = [n for i, n in enumerate(nomes) if alvo[i] != i]
    for i, n in enumerate(nomes):
        if alvo[i] != i:
            d[n] = d[nomes[alvo[i]]]
    with open(pkl, 'wb') as f:
        pickle.dump(d, f)
    print(f'hamer_completar: {len(trocados)} de {len(nomes)} quadros completados com o vizinho válido')


if __name__ == '__main__':
    if sys.argv[1:] == ['--teste']:
        assert mais_proximo([2, 5], 7) == [2, 2, 2, 2, 5, 5, 5]
        assert valido(['o', 'c', 's', [0, 1]], True) and not valido(['o', 'c', 's', [1]], True)
        assert valido(['o', 'c', 's', [1]], False) and not valido(None, False)
        print('ok')
    else:
        main(*sys.argv[1:4])
