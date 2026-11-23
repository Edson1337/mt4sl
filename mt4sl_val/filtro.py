"""Filtro de validade da semente (C1, C2, C3) e limiares calibrados com a própria amostra.

- C2 (preservação) compara a semente gerada com a original por DTW sobre atributos que não dependem das
  proporções do corpo nem da posição na imagem (movimento relativo e forma das mãos). O limiar é um quantil
  da variação natural entre sinalizadores diferentes fazendo o mesmo sinal no treino.
- C1 (novidade) mede a distância ao vídeo de treino mais próximo da mesma glosa no espaço que o SUT consome:
  pontos normalizados pelos ombros (como o ST-GCN) para modelos de pontos e embeddings do V-JEPA 2 para modelos de pixels. O limiar é um
  quantil da novidade dos sinalizadores retidos (padrão-ouro): a semente sintética precisa ser tão nova quanto eles.
  Medido em 23/11: esse limiar aceita 96% dos pares de glosas DIFERENTES (AUC 0,75), então sozinho não garante o sinal.
  Por isso o C2 também exige (a) o vizinho mais próximo por DTW, entre todas as referências, ser da mesma glosa
  (reconhecedor independente do SUT) e (b) mãos detectadas em pelo menos `filtro.fracao_maos` dos quadros em que eram
  detectadas na semente (o DTW ignora quadros sem mão). Colunas C2_dtw, C2_glosa e C2_maos guardam cada parte.
- C3 (reconhecimento) é o top-1 do SUT igual à glosa.

Frases (sinalização contínua, ex.: CoSign): a "glosa" do manifesto é a sequência de glosas separadas por espaço e o
SUT devolve sequências no top-k; o C3 exige a frase inteira certa. O trecho ativo vai do primeiro ao último sinal, e o
C2 (DTW) compara a frase toda. Aumente `filtro.quadros_c1` para frases (~32 por sinal).
"""
from __future__ import annotations

import numpy as np

from . import pontos as P

try:  # acelera o DTW quando o numba está instalado
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


# ------------------------------------------------------------------ DTW
def _custos(A, B, W):
    d = A[:, None, :] - B[None, :, :]
    m = np.isfinite(d)
    sq = np.where(m, d * d, 0.0) * W
    peso = (m * W).sum(-1)
    c = np.sqrt(sq.sum(-1) / np.where(peso > 0, peso, np.nan))
    return np.where(np.isfinite(c), c, 1.0)


def _dp_py(C):
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[n, m]


_dp = njit(cache=True)(_dp_py) if njit else _dp_py


def dtw(A, B, W=None):
    """DTW com custo euclidiano ponderado e tolerante a NaN, normalizado por (n + m)."""
    if len(A) == 0 or len(B) == 0:
        return np.nan
    W = np.ones(A.shape[1], np.float32) if W is None else W
    return float(_dp(_custos(A, B, W).astype(np.float64)) / (len(A) + len(B)))


# ------------------------------------------------------------------ espaços de representação
def atributos_sinal(d, fps):
    """Atributos invariantes ao corpo, recortados ao trecho ativo do sinal (usados no C2)."""
    ini, fim = P.segmento_ativo(d)
    f = P.atributos(d, fps)
    passo = max(1, int(round(d['fps'] / fps)))
    return f[ini // passo: fim // passo + 1]


def entrada_pontos(d, n=32):
    """Pontos no espaço do ST-GCN do ASL Citizen, reamostrados para n quadros do trecho ativo.

    Como em ST-GCN/asl_citizen_dataset_pose.py: coordenadas normalizadas pela imagem, centradas no ponto médio dos
    ombros e divididas pela largura dos ombros (médias do vídeo). Posição e tamanho na imagem não contam como novidade.
    """
    ini, fim = P.segmento_ativo(d)
    sel = np.concatenate([d['pose'][:, [P.NARIZ, 11, 12, 13, 14, 15, 16], :2], d['lh'][..., :2], d['rh'][..., :2]], axis=1)
    if d.get('_pixels'):
        sel = sel / np.array([d['w'], d['h']], np.float32)
    centro = np.nanmean((sel[:, 1] + sel[:, 2]) / 2, axis=0)
    larg = np.nanmean(np.linalg.norm(sel[:, 1] - sel[:, 2], axis=1))
    sel = (sel - centro) / larg
    sel = sel[ini:fim + 1]
    idx = np.linspace(0, len(sel) - 1, n)
    from .perturbacao import reamostrar
    return reamostrar(sel, idx).reshape(n, -1)


def dist_entrada(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return np.nan
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def dist_cos(a, b):
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _excursao(ang):
    """max - min de um ângulo (rad) ao longo do tempo, desfazendo os saltos de 360 graus; em graus."""
    a = ang[np.isfinite(ang)]
    return float(np.degrees(np.ptp(np.unwrap(a)))) if len(a) > 1 else np.nan


def cinematica(d):
    """Extremos do movimento no trecho ativo, por braço, para checar se a perturbação continua humanamente plausível.

    alcance: maior distância pulso-pescoço; elevacao: maior ângulo do braço em relação à vertical para baixo (graus);
    giro_braco / giro_cotovelo: excursão (máx - mín, graus, sem saltos de 360) da direção do braço e do ângulo do
    cotovelo, que é o que a amplitude multiplica; vel: maior velocidade do pulso. Distâncias em larguras de ombro,
    velocidade em larguras/s.
    """
    if not d.get('_pixels'):
        d = P.para_pixels(d)
    ini, fim = P.segmento_ativo(d)
    z = d['pose'][ini:fim + 1, :, :2].astype(np.float64)
    larg = np.nanmedian(np.linalg.norm(z[:, P.OMBRO_E] - z[:, P.OMBRO_D], axis=1))
    pesc = (z[:, P.OMBRO_E] + z[:, P.OMBRO_D]) / 2
    r = {}
    for lado, (o, c, p) in {'e': (P.OMBRO_E, P.COTOVELO_E, P.PULSO_E), 'd': (P.OMBRO_D, P.COTOVELO_D, P.PULSO_D)}.items():
        braco, ante = z[:, c] - z[:, o], z[:, p] - z[:, c]
        cot = np.arctan2(braco[:, 0] * ante[:, 1] - braco[:, 1] * ante[:, 0], (braco * ante).sum(1))
        elev = np.degrees(np.arccos(np.clip(braco[:, 1] / np.linalg.norm(braco, axis=1), -1, 1)))  # y da imagem cresce para baixo
        with np.errstate(all='ignore'):
            r[f'alcance_{lado}'] = np.nanmax(np.linalg.norm(z[:, p] - pesc, axis=1)) / larg
            r[f'elevacao_{lado}'] = np.nanmax(elev)
            r[f'giro_braco_{lado}'] = _excursao(np.arctan2(braco[:, 1], braco[:, 0]))
            r[f'giro_cotovelo_{lado}'] = _excursao(cot)
            r[f'vel_{lado}'] = np.nanmax(np.linalg.norm(np.diff(z[:, p], axis=0), axis=1)) * d['fps'] / larg
    return r


# ------------------------------------------------------------------ limiares
def calcular_limiares(man, pts, emb, cfg):
    """man: manifesto; pts: video_id -> pontos; emb: video_id -> embedding (ou vazio).

    Devolve (limiares, distribuições) para registro e para os gráficos.
    """
    fps = cfg['pontos']['fps_analise']
    fq = cfg['filtro']
    refs = man[man.papel.isin(['semente', 'referencia_treino'])]
    ouro = man[man.papel == 'padrao_ouro']
    sinal = {v: atributos_sinal(pts[v], fps) for v in man.video_id if v in pts}
    entrada = {v: entrada_pontos(pts[v], fq.get('quadros_c1', 32)) for v in man.video_id if v in pts}

    natural, nov_pontos_ouro, nov_lat_ouro, nov_pontos_vistos = [], [], [], []
    for g, rg in refs.groupby('glosa'):
        lst = [r for r in rg.itertuples() if r.video_id in sinal]
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[i].participante != lst[j].participante:
                    natural.append(dtw(sinal[lst[i].video_id], sinal[lst[j].video_id], P.PESOS))
        for r in lst:  # novidade de um vídeo visto em relação aos outros vídeos de treino
            outros = [entrada[o.video_id] for o in lst if o.video_id != r.video_id]
            if outros:
                nov_pontos_vistos.append(min(dist_entrada(entrada[r.video_id], o) for o in outros))
        for o in ouro[ouro.glosa == g].itertuples():
            if o.video_id in entrada:
                nov_pontos_ouro.append(min(dist_entrada(entrada[o.video_id], entrada[r.video_id]) for r in lst))
            if emb and o.video_id in emb:
                nov_lat_ouro.append(min(dist_cos(emb[o.video_id], emb[r.video_id]) for r in lst if r.video_id in emb))

    def q(x, qq):
        x = np.asarray([v for v in x if np.isfinite(v)])
        return float(np.quantile(x, qq)) if len(x) else np.nan

    lim = {'c2_preservacao_max': q(natural, fq['quantil_preservacao']),
           'c1_pontos_min': q(nov_pontos_ouro, fq['quantil_novidade']),
           'c1_latente_min': q(nov_lat_ouro, fq['quantil_novidade']) if nov_lat_ouro else None,
           'n_pares_variacao_natural': len(natural), 'n_padrao_ouro': len(nov_pontos_ouro)}
    dist = {'variacao_natural': natural, 'novidade_pontos_ouro': nov_pontos_ouro,
            'novidade_pontos_vistos': nov_pontos_vistos, 'novidade_latente_ouro': nov_lat_ouro}
    return lim, dist, sinal, entrada


# ------------------------------------------------------------------ avaliação de um vídeo gerado
def avaliar(gerado, semente, glosa, man, sinal, entrada, emb, lim, pts_gerado, emb_gerado, fps, topk=None, n_c1=32):
    """Métricas e critérios de um vídeo gerado. topk: {sut: [(glosa, score), ...]}."""
    refs = man[man.papel.isin(['semente', 'referencia_treino'])]
    s_g = atributos_sinal(pts_gerado, fps)
    e_g = entrada_pontos(pts_gerado, n_c1)
    mesma = refs[refs.glosa == glosa]
    r = {'video': gerado, 'semente': semente, 'glosa': glosa}
    r['d_preservacao'] = dtw(s_g, sinal[semente], P.PESOS)
    # reconhecedor independente (1-NN por DTW sobre todas as referências)
    melhores = {}
    for ref in refs.itertuples():
        if ref.video_id in sinal:
            dd = dtw(s_g, sinal[ref.video_id], P.PESOS)
            melhores[ref.glosa] = min(melhores.get(ref.glosa, np.inf), dd)
    r['nn_glosa'] = min(melhores, key=melhores.get) if melhores else None
    r['d_novidade_pontos'] = min(dist_entrada(e_g, entrada[v]) for v in mesma.video_id if v in entrada)
    r['d_semente_pontos'] = dist_entrada(e_g, entrada[semente])
    if emb_gerado is not None and emb:
        r['d_novidade_latente'] = min(dist_cos(emb_gerado, emb[v]) for v in mesma.video_id if v in emb)
    else:
        r['d_novidade_latente'] = np.nan
    r['C1_pontos'] = bool(r['d_novidade_pontos'] >= lim['c1_pontos_min'])
    r['C1_latente'] = bool(lim.get('c1_latente_min') is not None and np.isfinite(r['d_novidade_latente'])
                           and r['d_novidade_latente'] >= lim['c1_latente_min'])
    for sut, lst in (topk or {}).items():
        glosas = [g for g, _ in lst] if lst else []
        r[f'{sut}_top1'] = glosas[0] if glosas else None
        r[f'C3_{sut}'] = bool(glosas and glosas[0] == glosa)
        r[f'{sut}_no_top3'] = bool(glosa in glosas[:3])
    return r


def taxa_maos(d):
    """Fração dos quadros com pelo menos uma mão detectada."""
    return float(np.mean(np.isfinite(d['lh'][:, 0, 0]) | np.isfinite(d['rh'][:, 0, 0])))


def recalcular_c2(df, pts, lim, cfg):
    """C2 = distância DTW <= limiar E vizinho mais próximo da mesma glosa E mãos presentes; depois refaz a validade.

    Funciona sobre um df já avaliado (precisa de d_preservacao, nn_glosa, glosa, maos_detectadas e semente).
    """
    maos_semente = df['semente'].map(lambda s: taxa_maos(pts[s]))
    df['C2_dtw'] = df['d_preservacao'] <= lim['c2_preservacao_max']
    df['C2_glosa'] = df['nn_glosa'] == df['glosa']
    df['C2_maos'] = df['maos_detectadas'] >= cfg['filtro'].get('fracao_maos', 0.5) * maos_semente
    df['C2'] = df['C2_dtw'] & df['C2_glosa'] & df['C2_maos']
    return validade_por_sut(df, cfg)


def validade_por_sut(df, cfg):
    """Acrescenta colunas 'valida_<sut>' combinando C1 do espaço certo, C2 e C3."""
    for nome, s in cfg['sut'].items():
        if not s.get('ativo') or f'C3_{nome}' not in df:
            continue
        if s['entrada'] == 'pixels':
            if df['d_novidade_latente'].isna().all():
                print(f'Aviso: V-JEPA 2 desativado; para {nome}, a validade usa só C2 e C3 (sem C1 latente).')
                c1 = True
            else:
                c1 = df['C1_latente']
        else:
            c1 = df['C1_pontos']
        c3 = df[f'C3_{nome}']  # NaN onde o SUT não se aplica (ex.: I3D na estratégia de pontos)
        df[f'C3_{nome}'] = c3.astype(float)
        df[f'{nome}_no_top3'] = df[f'{nome}_no_top3'].astype(float)
        df[f'valida_{nome}'] = (c1 & df['C2'] & (c3 == 1)).astype(float).where(c3.notna())
    return df
