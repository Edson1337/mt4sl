"""Seleção da amostra do ASL Citizen: sementes (treino), referências de treino e padrão-ouro (teste)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _ler_split(cfg, nome):
    a = cfg['asl_citizen']
    df = pd.read_csv(Path(cfg['pastas']['asl_citizen']) / a['splits'][nome])
    c = a['colunas']
    df = df.rename(columns={c['participante']: 'participante', c['video']: 'video', c['glosa']: 'glosa'})
    faltando = {'participante', 'video', 'glosa'} - set(df.columns)
    if faltando:
        raise KeyError(f'Colunas ausentes em {nome}: {faltando}. Ajuste asl_citizen.colunas no config.yaml.')
    df['split'] = nome
    df['video_id'] = df['video'].map(lambda v: Path(str(v)).stem)
    df['caminho'] = df['video'].map(lambda v: str(Path(cfg['pastas']['asl_citizen']) / a['videos'] / str(v)))
    return df[['video_id', 'participante', 'glosa', 'split', 'caminho']]


def montar_amostra(cfg) -> pd.DataFrame:
    """Devolve o manifesto com a coluna 'papel' (semente, referencia_treino, padrao_ouro)."""
    p = cfg['amostra']
    rng = np.random.default_rng(p['semente_aleatoria'])
    tr, te = _ler_split(cfg, 'treino'), _ler_split(cfg, 'teste')

    n_tr = tr.groupby('glosa')['participante'].nunique()
    n_te = te.groupby('glosa')['participante'].nunique()
    elegiveis = sorted(set(n_tr[n_tr >= p['sementes_por_glosa']].index) & set(n_te[n_te >= p['padrao_ouro_por_glosa']].index))
    if p.get('glosas'):
        glosas = [g for g in p['glosas'] if g in elegiveis]
        if len(glosas) < len(p['glosas']):
            print('Aviso: glosas sem vídeos suficientes foram ignoradas:', sorted(set(p['glosas']) - set(glosas)))
    else:
        glosas = list(rng.choice(elegiveis, size=min(p['n_glosas'], len(elegiveis)), replace=False))

    linhas = []
    for g in sorted(glosas):
        tg = tr[tr.glosa == g].sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        # sementes: um vídeo por participante
        sementes = tg.drop_duplicates('participante').head(p['sementes_por_glosa'])
        refs = tg.head(p['max_referencias_treino_por_glosa'])
        refs = pd.concat([refs, sementes]).drop_duplicates('video_id')  # as sementes também são referências de treino
        ouro = te[te.glosa == g].sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        ouro = ouro.drop_duplicates('participante').head(p['padrao_ouro_por_glosa'])
        for _, r in refs.iterrows():
            linhas.append({**r, 'papel': 'semente' if r.video_id in set(sementes.video_id) else 'referencia_treino'})
        for _, r in ouro.iterrows():
            linhas.append({**r, 'papel': 'padrao_ouro'})
    df = pd.DataFrame(linhas)
    df['existe'] = df.caminho.map(lambda c: Path(c).exists())
    return df.reset_index(drop=True)


def resumo(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index='glosa', columns='papel', values='video_id', aggfunc='count', fill_value=0)


def extrair_do_zip(cfg, zip_path, man: pd.DataFrame | None = None) -> int:
    """Extrai do zip do ASL Citizen só o necessário: as partições (sem `man`) ou os vídeos do manifesto que faltam.

    Os membros são achados pelo fim do caminho, então funciona com ou sem pasta-raiz dentro do zip.
    Devolve quantos arquivos foram extraídos.
    """
    import shutil
    import zipfile
    raiz, a = Path(cfg['pastas']['asl_citizen']), cfg['asl_citizen']
    if man is None:
        alvos = {str(Path(rel)): raiz / rel for rel in a['splits'].values() if not (raiz / rel).exists()}
    else:
        falta = man[~man.caminho.map(lambda c: Path(c).exists())]
        alvos = {str(Path(a['videos']) / Path(c).name): Path(c) for c in falta.caminho}
    if not alvos:
        return 0
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            chave = next((k for k in alvos if m == k or m.endswith('/' + k)), None)
            if chave is None:
                continue
            destino = alvos.pop(chave)
            destino.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(destino, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            n += 1
            if not alvos:
                break
    if alvos:
        print(f'Aviso: {len(alvos)} arquivos não estão no zip, por exemplo {next(iter(alvos))}')
    return n
