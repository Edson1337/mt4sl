"""Estratégia SynLibras: pontos perturbados -> OpenPose JSON -> transfer.py do SynLibras -> vídeo no enquadramento original.

O SynLibras foi treinado com quadros do RWTH-PHOENIX-Weather 2014 recortados em 260 x 260 (fundo cinza, roupa escura).
A aparência vem de UMA imagem de referência; o movimento vem dos pontos. Por isso:
- identidade nova = pontos perturbados + foto de uma pessoa que não está nos dados do SUT;
- controle = pontos originais + um quadro da própria semente (mede só o artefato do gerador).
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np

from . import pontos as P
from .perturbacao import nova_identidade_pontos
from .util import gravar_video, ler_video, rodar_no_ambiente, salvar_json, sha256

TAM = 260


def checar(cfg):
    s = cfg['synlibras']
    ck = Path(s['checkpoint_dir']) / s['nome_rede'] / 'checkpoint_valid.pt'
    return {'repo': Path(s['repo'], 'transfer.py').exists(), 'checkpoint': ck.exists(), 'caminho_checkpoint': str(ck)}


def preparar_aparencia(img_rgb, complexidade=1, escala=3.0):
    """Recorta uma foto de meio corpo no mesmo enquadramento usado para os pontos (260 x 260)."""
    d = P.extrair(None, quadros=[img_rgb], complexidade=complexidade, estatico=True)
    if not np.isfinite(d['pose'][0, P.OMBRO_E, 0]):
        raise ValueError('Nenhuma pessoa detectada na imagem de aparência.')
    return P.recortar(img_rgb, P.caixa_tronco(d, escala), TAM)


def _colar(recorte, caixa, w, h):
    """Devolve o quadro gerado no enquadramento do vídeo original, com a cor de borda do recorte ao redor."""
    import cv2
    x0, y0, lado = caixa
    lado_i = max(1, int(round(lado)))
    rec = cv2.resize(recorte, (lado_i, lado_i), interpolation=cv2.INTER_CUBIC)
    borda = np.concatenate([recorte[0], recorte[-1], recorte[:, 0], recorte[:, -1]])
    tela = np.empty((h, w, 3), np.uint8)
    tela[:] = np.median(borda, axis=0).astype(np.uint8)
    xi, yi = int(round(x0)), int(round(y0))
    ax0, ay0 = max(0, xi), max(0, yi)
    ax1, ay1 = min(w, xi + lado_i), min(h, yi + lado_i)
    if ax1 > ax0 and ay1 > ay0:
        tela[ay0:ay1, ax0:ax1] = rec[ay0 - yi:ay1 - yi, ax0 - xi:ax1 - xi]
    return tela


def gerar(cfg, semente_id, video, pts, ident, aparencia_rgb, pasta_saida, manter_temporarios=False):
    """Gera o vídeo de uma identidade para uma semente e devolve os metadados (inclui tempos)."""
    import cv2
    s = cfg['synlibras']
    pasta = Path(pasta_saida)
    entrada, saida = pasta / '_entrada', pasta / '_saida'
    for p_ in (entrada / 'frames', entrada / 'keypoints'):
        p_.mkdir(parents=True, exist_ok=True)
    tempos = {}
    t0 = time.time()
    px = P.para_pixels(pts)
    novo = nova_identidade_pontos(px, ident)
    escala = s.get('escala_caixa', 3.0)
    caixa = P.caixa_tronco(novo, escala)
    if aparencia_rgb is None:  # controle: quadro de repouso antes do sinal (no meio do sinal, mãos tapam o rosto)
        quadros, _ = ler_video(video)
        ini, _ = P.segmento_ativo(pts)
        aparencia_rgb = P.recortar(quadros[ini // 2], P.caixa_tronco(px, escala), TAM)
    cv2.imwrite(str(entrada / 'frames' / 'ref.png'), cv2.cvtColor(aparencia_rgb, cv2.COLOR_RGB2BGR))
    T = novo['pose'].shape[0]
    import json
    for t in range(T):
        with open(entrada / 'keypoints' / f'{t:05d}_keypoints.json', 'w') as f:
            json.dump(P.para_openpose(novo, t, caixa, TAM), f)
    tempos['preparo_s'] = time.time() - t0

    cmd = (f"python transfer.py {s['nome_rede']} {s['checkpoint_dir']} {entrada} "
           f"--out_dir {saida} --batch_size {s.get('lote', 6)}")
    tempos['gerador_s'] = rodar_no_ambiente(s['ambiente_conda'], cmd, cwd=s['repo'], log=pasta / 'synlibras.log', gpu=s.get('gpu'))

    t0 = time.time()
    arqs = sorted((saida / 'ref').glob('ref_*.png'))
    if len(arqs) != T:
        raise RuntimeError(f'SynLibras gerou {len(arqs)} quadros, esperados {T}. Veja {pasta / "synlibras.log"}.')
    w, h = int(pts['w']), int(pts['h'])
    quadros = [_colar(cv2.cvtColor(cv2.imread(str(a)), cv2.COLOR_BGR2RGB), caixa, w, h) for a in arqs]
    destino = gravar_video(quadros, pasta / 'video.mp4', float(pts['fps']))
    tempos['montagem_s'] = time.time() - t0
    if not manter_temporarios:
        shutil.rmtree(saida, ignore_errors=True)
        shutil.rmtree(entrada / 'keypoints', ignore_errors=True)
    meta = {'estrategia': 'synlibras', 'semente': semente_id, 'identidade': ident, 'caixa': caixa,
            'quadros': T, 'fps': float(pts['fps']), 'video': str(destino), 'sha256': sha256(destino), 'tempos': tempos,
            'tempo_total_s': sum(tempos.values())}
    salvar_json(meta, pasta / 'meta.json')
    return meta
