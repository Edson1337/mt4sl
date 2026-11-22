"""Execução dos modelos sob teste (I3D, ST-GCN) por comando externo, com cache por hash do vídeo.

Contrato do comando (ver sut_wrapper_modelo.py): recebe {video} e {saida}; grava em {saida} um JSON
{"topk": [["GLOSA", score], ...]} com as glosas escritas como nos CSVs do ASL Citizen.
"""
from __future__ import annotations

from pathlib import Path

from .util import ler_json, rodar_no_ambiente, sha256


def prever(cfg, nome, video, pasta_cache):
    s = cfg['sut'][nome]
    h = sha256(video)[:16]
    saida = Path(pasta_cache) / nome / f'{h}.json'
    if not saida.exists():
        saida.parent.mkdir(parents=True, exist_ok=True)
        cmd = s['comando'].format(video=str(video), saida=str(saida))
        rodar_no_ambiente(s.get('ambiente_conda'), cmd, log=str(saida) + '.log', gpu=s.get('gpu'))
    return [tuple(x) for x in ler_json(saida)['topk']]


def ativos(cfg):
    return [n for n, s in cfg['sut'].items() if s.get('ativo')]


def prever_todos(cfg, video, pasta_cache):
    return {n: prever(cfg, n, video, pasta_cache) for n in ativos(cfg)}
