"""Execução dos modelos sob teste (I3D, ST-GCN) por comando externo, com cache por hash do vídeo.

Contrato do comando (ver sut_wrapper.py): recebe {video} e {saida}; grava em {saida} um JSON
{"topk": [["GLOSA", score], ...]} com as glosas escritas como nos CSVs do ASL Citizen.
Modelos de pontos podem ter também `comando_pontos`, que recebe {pontos} (.npz de mt4sl_val/pontos.py) no lugar do
vídeo; é o que a estratégia de pontos usa. Para frases, cada item do top-k é a sequência de glosas separadas por espaço.
"""
from __future__ import annotations

import shlex
from pathlib import Path

from .util import ler_json, rodar_no_ambiente, sha256


def prever(cfg, nome, video, pasta_cache, pontos=False):
    s = cfg['sut'][nome]
    h = sha256(video)[:16]
    saida = Path(pasta_cache) / nome / f'{h}.json'
    if not saida.exists():
        saida.parent.mkdir(parents=True, exist_ok=True)
        cmd = s['comando_pontos' if pontos else 'comando'].format(video=shlex.quote(str(video)), pontos=shlex.quote(str(video)), saida=shlex.quote(str(saida)))
        for tentativa in range(3):  # o I3D cai com SIGSEGV em ~1 de 10 execuções no WSL, sem relação com o vídeo
            try:
                rodar_no_ambiente(s.get('ambiente_conda'), cmd, log=str(saida) + '.log', gpu=s.get('gpu'))
                break
            except RuntimeError:
                if tentativa == 2:
                    raise
    return [tuple(x) for x in ler_json(saida)['topk']]


def ativos(cfg, pontos=False):
    return [n for n, s in cfg['sut'].items() if s.get('ativo') and (not pontos or s.get('comando_pontos'))]


def prever_todos(cfg, video, pasta_cache, pontos=False):
    return {n: prever(cfg, n, video, pasta_cache, pontos) for n in ativos(cfg, pontos)}
