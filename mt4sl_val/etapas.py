"""Etapas do notebook. Cada etapa grava seus resultados no disco e pula o que já foi feito (pode ser retomada)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import amostra, filtro, perturbacao, pontos, relatorio, smplx_pipeline, sut, synlibras
from .util import ler_json, ler_video, salvar_json, sha256


# ------------------------------------------------------------------ amostra e pontos
def etapa_amostra(cfg, refazer=False):
    if cfg.get('colab') and not cfg['colab'].get('asl_citizen_autorizado'):
        raise PermissionError('perfil colab: vídeos do ASL Citizen numa VM do Google exigem decisão registrada '
                              '(colab.asl_citizen_autorizado em config.colab.yaml); ver README, seção Colab')
    destino = cfg.pasta('amostra') / 'manifesto.csv'
    if destino.exists() and not refazer:
        man = pd.read_csv(destino)
        man['existe'] = man.caminho.map(lambda c: Path(c).exists())  # os vídeos podem ter sido extraídos depois do sorteio
    else:
        man = amostra.montar_amostra(cfg)
        man.to_csv(destino, index=False)
    # o id vira nome de pasta, argumento de shell e campo do data/signs.txt do DexAvatar (separado por espaço);
    # há ids com espaço no ASL Citizen (ex.: "...-PICK 2"). O caminho do vídeo continua o original.
    man['video_id'] = man.video_id.astype(str).str.replace(r'\s+', '_', regex=True)
    assert man.video_id.is_unique, 'ids repetidos depois de trocar espaços por _'
    return man


def etapa_pontos(cfg, videos: pd.DataFrame | list, subpasta='originais'):
    """Extrai (ou carrega) os pontos de cada vídeo; aceita o manifesto ou uma lista de (id, caminho)."""
    pasta = cfg.pasta('pontos', subpasta)
    itens = list(zip(videos.video_id, videos.caminho)) if isinstance(videos, pd.DataFrame) else videos
    pts = {}
    for vid, caminho in tqdm(itens, desc=f'pontos ({subpasta})'):
        arq = pasta / f'{vid}.npz'
        if not arq.exists():
            pontos.extrair(caminho, arq, complexidade=cfg['pontos']['complexidade_mediapipe'])
        pts[vid] = pontos.carregar(arq)
    return pts


def etapa_embeddings(cfg, videos):
    if not cfg['filtro']['vjepa'].get('ativo'):
        return {}
    from . import vjepa
    pasta = cfg.pasta('embeddings')
    itens = list(zip(videos.video_id, videos.caminho)) if isinstance(videos, pd.DataFrame) else videos
    return {vid: vjepa.embedding(c, cfg, pasta) for vid, c in tqdm(itens, desc='V-JEPA 2')}


def etapa_limiares(cfg, man, pts, emb):
    lim, dist, sinal, entrada = filtro.calcular_limiares(man, pts, emb, cfg)
    salvar_json({'limiares': lim, 'distribuicoes': dist}, cfg.pasta('limiares') / 'limiares.json')
    return lim, dist, sinal, entrada


# ------------------------------------------------------------------ geração
def _aparencias(cfg, n):
    import cv2
    pasta = Path(cfg['pastas']['aparencias'])
    arqs = sorted([p for p in pasta.glob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]) if pasta.exists() else []
    if len(arqs) < n:
        raise FileNotFoundError(f'São necessárias {n} fotos de aparência em {pasta}; há {len(arqs)}.')
    cache = cfg.pasta('aparencias_recortadas')
    out = []
    for a in arqs[:n]:
        c = cache / (a.stem + '.png')
        if not c.exists():
            img = cv2.cvtColor(cv2.imread(str(a)), cv2.COLOR_BGR2RGB)
            cv2.imwrite(str(c), cv2.cvtColor(synlibras.preparar_aparencia(img, escala=cfg['synlibras'].get('escala_caixa', 3.0)), cv2.COLOR_RGB2BGR))
        out.append((a.name, cv2.cvtColor(cv2.imread(str(c)), cv2.COLOR_BGR2RGB)))
    return out


def etapa_synlibras(cfg, man, pts, idents, limite_sementes=None):
    sementes = man[man.papel == 'semente'].head(limite_sementes) if limite_sementes else man[man.papel == 'semente']
    aps = _aparencias(cfg, sum(1 for i in idents if not i['controle']))
    metas = []
    for s in tqdm(list(sementes.itertuples()), desc='SynLibras'):
        for ident in idents:
            pasta = cfg.pasta('geracao', 'synlibras', s.video_id, ident['id'])
            if (pasta / 'meta.json').exists():
                metas.append(ler_json(pasta / 'meta.json'))
                continue
            ap = None if ident['controle'] else aps[ident['aparencia']['indice']][1]
            m = synlibras.gerar(cfg, s.video_id, s.caminho, pts[s.video_id], ident, ap, pasta)
            m['aparencia_arquivo'] = None if ident['controle'] else aps[ident['aparencia']['indice']][0]
            salvar_json(m, pasta / 'meta.json')
            metas.append(m)
    return metas


def etapa_pontos_perturbados(cfg, man, pts, idents, limite_sementes=None, nome='pontos'):
    """Estratégia para modelos de pontos: a perturbação vai direto ao SUT, sem gerar vídeo.

    O modelo descarta a aparência (só vê o MediaPipe), então renderizar só acrescentaria o artefato do gerador.
    O controle é a própria semente; ele mede a diferença entre o nosso MediaPipe e o do SUT.
    """
    sementes = man[man.papel == 'semente'].head(limite_sementes) if limite_sementes else man[man.papel == 'semente']
    metas = []
    for s in sementes.itertuples():
        for ident in idents:
            pasta = cfg.pasta('geracao', nome, s.video_id, ident['id'])
            if (pasta / 'meta.json').exists():
                metas.append(ler_json(pasta / 'meta.json'))
                continue
            t0 = time.time()
            novo = pontos.de_pixels(perturbacao.nova_identidade_pontos(pontos.para_pixels(pts[s.video_id]), ident))
            arq = pasta / 'pontos.npz'
            np.savez_compressed(arq, **novo)
            dt = time.time() - t0
            m = {'estrategia': nome, 'semente': s.video_id, 'identidade': ident, 'video': None, 'pontos': str(arq),
                 'sha256': sha256(arq), 'quadros': int(novo['pose'].shape[0]), 'tempos': {'perturbacao_s': dt},
                 'tempo_total_s': dt}
            salvar_json(m, pasta / 'meta.json')
            metas.append(m)
    return metas


def _ajustar_em_paralelo(cfg, sementes, pts):
    """DexAvatar nas sementes ainda sem ajuste.json, `smplx.ajustes_paralelos` por vez, alternando as GPUs.

    A otimização usa um núcleo de CPU e < 1 GB de GPU, então várias cabem juntas. O preparo é sequencial
    porque escreve nos arquivos compartilhados data/signs.txt e data/segment.json do repositório.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    faltam = [s for s in sementes.itertuples() if not (cfg.pasta('geracao', 'smplx', s.video_id) / 'ajuste.json').exists()]
    if not faltam:
        return
    infos = {s.video_id: smplx_pipeline.preparar(cfg, s.video_id, s.caminho, pts[s.video_id]) for s in faltam}
    gpus = smplx_pipeline.gpus_ajuste(cfg)
    with ThreadPoolExecutor(max_workers=int(cfg['smplx'].get('ajustes_paralelos', 1))) as ex:
        fut = {ex.submit(smplx_pipeline.rodar_dexavatar, cfg, s.video_id, gpu=gpus[i % len(gpus)]): s.video_id
               for i, s in enumerate(faltam)}
        for f in tqdm(as_completed(fut), total=len(fut), desc='DexAvatar'):
            vid = fut[f]
            try:
                infos[vid]['dexavatar_s'] = f.result()
            except Exception as e:  # uma semente com erro não derruba as outras
                print(f'Aviso: DexAvatar falhou em {vid}: {e}')
                continue
            salvar_json(infos[vid], cfg.pasta('geracao', 'smplx', vid) / 'ajuste.json')


def etapa_smplx(cfg, man, pts, idents, limite_sementes=None):
    """Ajuste com o DexAvatar (caro, uma vez por semente) e renderização de cada identidade."""
    lim = limite_sementes or cfg['smplx'].get('max_sementes')
    sementes = man[man.papel == 'semente'].head(lim)
    fundos = []
    fd = Path(cfg['pastas'].get('fundos') or '')
    if cfg['pastas'].get('fundos') and fd.exists():
        import cv2
        fundos = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in sorted(fd.glob('*')) if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    _ajustar_em_paralelo(cfg, sementes, pts)
    metas, ajustes = [], []
    for s in tqdm(list(sementes.itertuples()), desc='SMPL-X'):
        base = cfg.pasta('geracao', 'smplx', s.video_id)
        reg = base / 'ajuste.json'
        if not reg.exists():
            continue  # o ajuste falhou (aviso acima)
        info = ler_json(reg)
        rec_arq = base / 'recuperado.npz'
        if rec_arq.exists():
            rec = dict(np.load(rec_arq))
            rec['erro_mm'] = float(rec['erro_mm'])
        else:
            t0 = time.time()
            rec = smplx_pipeline.recuperar(cfg, smplx_pipeline.carregar_ajuste(cfg, s.video_id))
            info['recuperacao_s'] = time.time() - t0
            info['erro_recuperacao_mm'] = rec['erro_mm']
            np.savez(rec_arq, **rec)
            salvar_json(info, reg)
        ajustes.append({'semente': s.video_id, **info})
        if rec['erro_mm'] > cfg['smplx']['tolerancia_recuperacao_mm']:
            print(f'Aviso: {s.video_id} com erro de recuperação de {rec["erro_mm"]:.1f} mm; confira as malhas.')
        w, h, fps = int(pts[s.video_id]['w']), int(pts[s.video_id]['h']), float(pts[s.video_id]['fps'])
        for ident in idents:
            pasta = cfg.pasta('geracao', 'smplx', s.video_id, ident['id'])
            if (pasta / 'meta.json').exists():
                metas.append(ler_json(pasta / 'meta.json'))
                continue
            fundo = fundos[ident['aparencia']['indice'] % len(fundos)] if fundos and not ident['controle'] else None
            m = smplx_pipeline.gerar(cfg, s.video_id, rec, ident, w, h, fps, pasta, fundo)
            # o ajuste do DexAvatar é dividido entre as identidades da semente para o tempo por vídeo
            m['tempo_ajuste_rateado_s'] = (info.get('dexavatar_s') or 0) / len(idents) + info.get('recuperacao_s', 0) / len(idents)
            m['tempo_total_s'] += m['tempo_ajuste_rateado_s']
            salvar_json(m, pasta / 'meta.json')
            metas.append(m)
    return metas, pd.DataFrame(ajustes)


# ------------------------------------------------------------------ avaliação
def etapa_avaliacao(cfg, man, pts, emb, lim, sinal, entrada, metas, arquivo='resultados.csv'):
    fps = cfg['pontos']['fps_analise']
    n_c1 = cfg['filtro'].get('quadros_c1', 32)
    glosa_de = dict(zip(man.video_id, man.glosa))
    cache_sut = cfg.pasta('sut_cache')
    linhas = []
    for m in tqdm(metas, desc='filtro C1-C3'):
        vid = f"{m['estrategia']}/{m['semente']}/{m['identidade']['id']}"
        eg = None
        if m.get('video') is None:  # estratégia de pontos: só os SUTs de pontos, sem MediaPipe nem V-JEPA
            pg = pontos.carregar(m['pontos'])
            topk = sut.prever_todos(cfg, m['pontos'], cache_sut, pontos=True)
        else:
            arq = cfg.pasta('pontos', 'gerados', m['estrategia'], m['semente']) / f"{m['identidade']['id']}.npz"
            if not arq.exists():
                pontos.extrair(m['video'], arq, complexidade=cfg['pontos']['complexidade_mediapipe'])
            pg = pontos.carregar(arq)
            if emb:
                from . import vjepa
                eg = vjepa.embedding(m['video'], cfg, cfg.pasta('embeddings'))
            topk = sut.prever_todos(cfg, m['video'], cache_sut)
        r = filtro.avaliar(vid, m['semente'], glosa_de[m['semente']], man, sinal, entrada, emb, lim, pg, eg, fps, topk, n_c1)
        r.update(estrategia=m['estrategia'], identidade=m['identidade']['id'], tempo_total_s=m['tempo_total_s'],
                 maos_detectadas=filtro.taxa_maos(pg))
        linhas.append(r)
    df = filtro.recalcular_c2(pd.DataFrame(linhas), pts, lim, cfg)
    df.to_csv(cfg.pasta('avaliacao') / arquivo, index=False)
    return df


def etapa_varredura(cfg, man, pts, idents, emb, lim, sinal, entrada, fatores=(1, 1.5, 2, 3)):
    """Perturbação de pontos com a intensidade multiplicada por cada fator: C1, C2 e C3 dos SUTs de pontos e plausibilidade.

    Cada fator é um número (vale para proporções, amplitude e ritmo) ou um dict, ex.: {'amplitude': 3, 'proporcoes': 1.5}.

    Implausível = algum extremo do movimento (filtro.cinematica) fora da faixa 1%-99% dos vídeos reais da amostra; a linha
    'reais (referência)' mostra quantos vídeos reais já caem fora, que é a taxa de base para comparar.
    Devolve (resumo por fator, fração fora da faixa por medida, linhas por vídeo).
    """
    metas, rotulos = [], {}
    for f in fatores:  # tudo 1 reaproveita a estratégia de pontos já avaliada; os outros não repetem o controle
        fc = perturbacao.fatores_componentes(f)
        um = all(v == 1 for v in fc.values())
        rot = f'x{f:g}' if not isinstance(f, dict) else 'p{proporcoes:g}_a{amplitude:g}_r{ritmo:g}'.format(**fc)
        nome = 'pontos' if um else f'pontos_{rot}'
        rotulos[nome] = 'x1' if um else rot
        ids_f = idents if um else [perturbacao.escalar_identidade(i, f) for i in idents[1:]]
        metas += etapa_pontos_perturbados(cfg, man, pts, ids_f, nome=nome)
    df = etapa_avaliacao(cfg, man, pts, emb, lim, sinal, entrada, metas, arquivo='varredura.csv')
    reais = pd.DataFrame([filtro.cinematica(pts[v]) for v in man.video_id if v in pts])
    faixa = reais.quantile([0.01, 0.99])
    cin = pd.DataFrame([{'semente': m['semente'], 'estrategia': m['estrategia'], 'identidade': m['identidade']['id'],
                         **filtro.cinematica(pontos.carregar(m['pontos']))} for m in metas])
    fora = (cin[faixa.columns] < faixa.loc[0.01]) | (cin[faixa.columns] > faixa.loc[0.99])
    cin['implausivel'] = fora.any(axis=1)
    df = df.merge(cin, on=['semente', 'estrategia', 'identidade'])
    df['fator'] = df.estrategia.map(rotulos)
    novas = df[df.identidade != 'controle']
    cols = {'n': ('video', 'count'), 'C1_pontos': ('C1_pontos', 'mean'), 'C2': ('C2', 'mean'), 'C2_glosa': ('C2_glosa', 'mean'),
            'C2_maos': ('C2_maos', 'mean'),
            'implausivel': ('implausivel', 'mean')}
    for n in sut.ativos(cfg, pontos=True):
        cols[f'C3_{n}'] = (f'C3_{n}', 'mean')
        cols[f'{n}_no_top3'] = (f'{n}_no_top3', 'mean')
        cols[f'valida_{n}'] = (f'valida_{n}', 'mean')
        novas = novas.assign(**{f'valida_plausivel_{n}': novas[f'valida_{n}'].astype(bool) & ~novas['implausivel']})
        cols[f'valida_plausivel_{n}'] = (f'valida_plausivel_{n}', 'mean')
    res = novas.groupby('fator', sort=False).agg(**cols).round(3)
    por_medida = pd.concat([fora, cin[['estrategia', 'identidade']]], axis=1)
    por_medida = por_medida[por_medida.identidade != 'controle'].groupby('estrategia', sort=False)[list(faixa.columns)].mean()
    fora_reais = (reais < faixa.loc[0.01]) | (reais > faixa.loc[0.99])  # base: quanto um vídeo real já cai fora
    por_medida.loc['reais (referência)'] = fora_reais.mean()
    por_medida['qualquer'] = list(cin[cin.identidade != 'controle'].groupby('estrategia', sort=False)['implausivel'].mean()) + [fora_reais.any(axis=1).mean()]
    por_medida = por_medida.round(2)
    return res, por_medida, df


def etapa_sut_referencia(cfg, man):
    """Acurácia dos SUTs nos vídeos originais (sementes e padrão-ouro): base de comparação para o C3."""
    if not sut.ativos(cfg):
        return pd.DataFrame()
    linhas = []
    for r in tqdm(list(man[man.papel.isin(['semente', 'padrao_ouro'])].itertuples()), desc='SUT nos originais'):
        tk = sut.prever_todos(cfg, r.caminho, cfg.pasta('sut_cache'))
        linha = {'video_id': r.video_id, 'papel': r.papel, 'glosa': r.glosa}
        for n, lst in tk.items():
            gl = [g for g, _ in lst]
            linha[f'{n}_top1'] = bool(gl and gl[0] == r.glosa)
            linha[f'{n}_top3'] = r.glosa in gl[:3]
        linhas.append(linha)
    df = pd.DataFrame(linhas)
    df.to_csv(cfg.pasta('avaliacao') / 'sut_originais.csv', index=False)
    return df
