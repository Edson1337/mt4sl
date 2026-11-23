"""Resumo por estratégia, gráficos e aplicação da regra de decisão do teste de viabilidade."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def resumo(df: pd.DataFrame, cfg) -> pd.DataFrame:
    df = df.copy()
    df['tipo'] = np.where(df['identidade'] == 'controle', 'controle', 'nova identidade')
    df['nn_correto'] = df['nn_glosa'] == df['glosa']
    cols = {'n': ('video', 'count'), 'tempo_medio_s': ('tempo_total_s', 'mean'),
            'C1_pontos': ('C1_pontos', 'mean'), 'C1_latente': ('C1_latente', 'mean'),
            'C2': ('C2', 'mean'), 'reconhecedor_independente': ('nn_correto', 'mean')}
    for parte in ('C2_dtw', 'C2_maos'):  # C2_glosa = reconhecedor_independente
        if parte in df:
            cols[parte] = (parte, 'mean')
    for n, s in cfg['sut'].items():
        if s.get('ativo') and f'C3_{n}' in df:
            cols[f'C3_{n}'] = (f'C3_{n}', 'mean')
            cols[f'{n}_no_top3'] = (f'{n}_no_top3', 'mean')
            cols[f'valida_{n}'] = (f'valida_{n}', 'mean')
    return df.groupby(['estrategia', 'tipo']).agg(**cols).round(3)


def decisao(res: pd.DataFrame, cfg) -> str:
    """Regra da proposta: a estratégia com maior aprovação conjunta em C2 e C3 gera as sementes para modelos de pixels."""
    pix = [n for n, s in cfg['sut'].items() if s.get('ativo') and s['entrada'] == 'pixels']
    try:
        novas = res.xs('nova identidade', level='tipo')
    except KeyError:
        return 'Sem vídeos de identidades novas para decidir.'
    linhas = []
    if pix:
        n = pix[0]
        if f'C3_{n}' not in novas:
            return 'O SUT de pixels ainda não foi executado; rode a etapa do C3.'
        pont = novas['C2'] * novas[f'C3_{n}']  # aproximação da aprovação conjunta (a taxa exata está em valida_*)
        if f'valida_{n}' in novas:
            pont = novas[f'valida_{n}']
        melhor = pont.idxmax()
        linhas.append(f'Para o modelo de pixels ({n}), a estratégia com maior taxa de sementes válidas é "{melhor}" '
                      f'({pont.max():.0%}).')
        if pont.max() == 0:
            linhas.append('Nenhuma estratégia produziu sementes válidas: relate a limitação e use apenas a '
                          'perturbação de pontos para os modelos de pose.')
    else:
        linhas.append('Ative um SUT de pixels (I3D) para aplicar a regra de decisão.')
    for n, s in cfg['sut'].items():
        if s.get('ativo') and s['entrada'] == 'pontos' and f'valida_{n}' in novas:
            linhas.append(f'Para o modelo de pontos ({n}): ' + ', '.join(
                f'{est} = {v:.0%}' for est, v in novas[f'valida_{n}'].items() if pd.notna(v)) + ' de sementes válidas.')
    try:
        ctrl = res.xs('controle', level='tipo')
        for est, r in ctrl.iterrows():
            linhas.append(f'Controle ({est}): C2 = {r["C2"]:.0%}' + ''.join(
                f', C3 {n} = {r[f"C3_{n}"]:.0%}' for n in pix if f'C3_{n}' in r and pd.notna(r[f'C3_{n}'])) +
                ' (queda aqui indica artefato do gerador, não da identidade).')
    except KeyError:
        pass
    return '\n'.join(linhas)


def graficos(df, dist, lim, pasta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    saidas = []

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(dist['variacao_natural'], bins=30, alpha=0.5, label='variação natural (treino)', density=True)
    for est, g in df.groupby('estrategia'):
        ax.hist(g['d_preservacao'].dropna(), bins=20, alpha=0.5, label=f'{est}: gerado vs semente', density=True)
    ax.axvline(lim['c2_preservacao_max'], color='k', ls='--', label='limiar C2')
    ax.set_xlabel('DTW (atributos do sinal)')
    ax.legend(fontsize=8)
    ax.set_title('C2: preservação do sinal')
    fig.tight_layout()
    saidas.append(pasta / 'c2_preservacao.png')
    fig.savefig(saidas[-1], dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(dist['novidade_pontos_vistos'], bins=30, alpha=0.5, label='vídeos de treino (vistos)', density=True)
    ax.hist(dist['novidade_pontos_ouro'], bins=20, alpha=0.5, label='padrão-ouro (sinalizadores retidos)', density=True)
    for est, g in df[df.identidade != 'controle'].groupby('estrategia'):
        ax.hist(g['d_novidade_pontos'].dropna(), bins=20, alpha=0.5, label=f'{est}: identidades novas', density=True)
    ax.axvline(lim['c1_pontos_min'], color='k', ls='--', label='limiar C1')
    ax.set_xlabel('distância ao treino mais próximo (entrada de pontos)')
    ax.legend(fontsize=8)
    ax.set_title('C1: novidade para modelos de pontos')
    fig.tight_layout()
    saidas.append(pasta / 'c1_novidade_pontos.png')
    fig.savefig(saidas[-1], dpi=150)
    plt.close(fig)
    return saidas
