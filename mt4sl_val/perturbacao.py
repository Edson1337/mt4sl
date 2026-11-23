"""Identidades sintéticas: proporções, espaço de sinalização, amplitude, ritmo (pontos) e forma corporal (betas do SMPL-X).

A perturbação preserva o sinal (mesmas configurações de mão e a mesma sequência de movimentos) e muda a execução,
dentro da variação natural entre sinalizadores. Rotação da câmera e velocidade uniforme NÃO entram aqui, porque são
as RMs 3 e 5: misturá-las com a identidade confundiria os resultados.

Nada aqui pode coincidir com as RMs 1 a 5 (iluminação, ruído, rotação, taxa de quadros, velocidade): a luz do Blender é
fixa, a taxa de quadros e a duração são as da semente, o ritmo é não uniforme e a amplitude gira ossos, não o quadro.
Escala global e deslocamento (câmera) ficam zerados no config. A novidade vem das proporções, da amplitude e do ritmo. Tudo vale para sinais isolados e para frases (sinalização contínua).
"""
from __future__ import annotations

import numpy as np

from .pontos import OMBRO_E, OMBRO_D, COTOVELO_E, COTOVELO_D, PULSO_E, PULSO_D, QUADRIL_E, QUADRIL_D, NARIZ, segmento_ativo

SEGUNDOS_POR_CICLO = 4.0  # o padrão de ritmo se repete a cada ~4 s: um ciclo nos sinais isolados, vários numa frase

PALETA_PELE = [(0.96, 0.80, 0.69), (0.89, 0.69, 0.55), (0.78, 0.56, 0.42), (0.63, 0.43, 0.30), (0.45, 0.30, 0.20), (0.33, 0.22, 0.15)]
PALETA_ROUPA = [(0.12, 0.14, 0.20), (0.55, 0.10, 0.12), (0.10, 0.35, 0.25), (0.25, 0.25, 0.28), (0.80, 0.78, 0.72), (0.15, 0.30, 0.55)]
PALETA_FUNDO = [(0.82, 0.82, 0.80), (0.60, 0.65, 0.70), (0.90, 0.88, 0.82), (0.45, 0.48, 0.50)]


def sortear_identidades(cfg, n=None, semente=None):
    """Lista de identidades; a primeira é sempre o controle (sem perturbação, aparência da própria semente)."""
    c = cfg['identidades']
    n = c['n_por_semente'] if n is None else n
    rng = np.random.default_rng(c['semente_aleatoria'] if semente is None else semente)
    fx = c['perturbacao_pontos']
    ids = [{'id': 'controle', 'controle': True, 'pontos': None, 'ritmo': None, 'beta': None, 'aparencia': None}]
    for i in range(n):
        u = lambda a: float(1 + rng.uniform(-a, a))
        pontos = {'largura_ombros': u(fx['largura_ombros']), 'braco': u(fx['braco']), 'antebraco': u(fx['antebraco']),
                  'mao': u(fx['mao']), 'cabeca': u(fx['cabeca']), 'escala_global': u(fx['escala_global']),
                  'dx': float(rng.uniform(-1, 1) * fx['deslocamento_espaco']),
                  'dy': float(rng.uniform(-1, 1) * fx['deslocamento_espaco'])}
        ritmo = {'c': float(rng.uniform(0.5, 1.0) * c['ritmo']['amplitude'] * rng.choice([-1, 1])),
                 'k': int(rng.integers(1, 3))}
        b = c['smplx_beta']
        beta = np.clip(rng.normal(0, b['desvio'], b['n_componentes']), -b['limite'], b['limite']).round(3).tolist()
        aparencia = {'indice': i, 'pele': PALETA_PELE[int(rng.integers(len(PALETA_PELE)))],
                     'roupa': PALETA_ROUPA[int(rng.integers(len(PALETA_ROUPA)))],
                     'fundo': PALETA_FUNDO[int(rng.integers(len(PALETA_FUNDO)))]}
        ids.append({'id': f'id{i + 1:02d}', 'controle': False, 'pontos': pontos, 'ritmo': ritmo, 'beta': beta, 'aparencia': aparencia})
    # sorteio à parte para não mudar as identidades já geradas (betas, ritmo e aparência continuam iguais)
    rng_a = np.random.default_rng([c['semente_aleatoria'] if semente is None else semente, 1])
    for ident in ids[1:]:
        ident['pontos']['amplitude'] = float(1 + rng_a.uniform(-1, 1) * fx.get('amplitude', 0.0))
    return ids


PROPORCOES = ('largura_ombros', 'braco', 'antebraco', 'mao', 'cabeca')


def fatores_componentes(f):
    """f numérico vale para os três componentes; ou dict com 'proporcoes', 'amplitude', 'ritmo' (ausente = 1)."""
    if isinstance(f, dict):
        return {k: float(f.get(k, 1)) for k in ('proporcoes', 'amplitude', 'ritmo')}
    return dict.fromkeys(('proporcoes', 'amplitude', 'ritmo'), float(f))


def escalar_identidade(ident, f):
    """Mesma identidade com os desvios multiplicados (ver fatores_componentes); o controle não muda. Usada na varredura."""
    if ident.get('controle'):
        return ident
    fc = fatores_componentes(f)
    q = {k: (1 + (v - 1) * fc['proporcoes'] if k in PROPORCOES else v) for k, v in ident['pontos'].items()}
    q['amplitude'] = 1 + (ident['pontos'].get('amplitude', 1.0) - 1) * fc['amplitude']
    r = dict(ident['ritmo'], c=float(np.clip(ident['ritmo']['c'] * fc['ritmo'], -0.9, 0.9)))  # |c| < 1 mantém o tempo monotônico
    return {**ident, 'pontos': q, 'ritmo': r}


# ------------------------------------------------------------------ ritmo
def mapa_temporal(T, ritmo, fps=None):
    """tau(i) em [0, T-1], monotônico, com tau(0)=0 e tau(T-1)=T-1 (duração preservada).

    Com fps, o número de ciclos cresce com a duração, para que numa frase cada sinal tenha o próprio ritmo.
    Monotonia: dtau/di = 1 + c·cos(pi·k·u) > 0 para |c| < 1, qualquer que seja k.
    """
    i = np.arange(T, dtype=np.float64)
    if not ritmo or T < 3:
        return i
    u = i / (T - 1)
    k, c = ritmo['k'], ritmo['c']
    if fps:
        k *= max(1, round(T / fps / SEGUNDOS_POR_CICLO))
    return i + c * np.sin(np.pi * k * u) * (T - 1) / (np.pi * k)


def reamostrar(arr, tau):
    """Interpolação linear no tempo tolerante a NaN (usa o vizinho válido quando um dos lados falta)."""
    T = arr.shape[0]
    i0 = np.clip(np.floor(tau).astype(int), 0, T - 1)
    i1 = np.clip(i0 + 1, 0, T - 1)
    w = (tau - i0).reshape((-1,) + (1,) * (arr.ndim - 1)).astype(arr.dtype)
    a, b = arr[i0], arr[i1]
    out = a * (1 - w) + b * w
    out = np.where(np.isnan(a), b, out)
    out = np.where(np.isnan(b), a, out)
    return out


# ------------------------------------------------------------------ proporções e espaço (pontos 2D em pixels)
def _amplitude_bracos(pose, a, ini, fim, rampa=5):
    """Muda o tamanho do movimento dos braços sem mudar o comprimento dos ossos.

    O desvio angular de cada osso (braço, antebraço) em relação à direção média no trecho ativo é multiplicado por a.
    No repouso nada muda, com rampa de `rampa` quadros nas bordas. Altera pose no lugar e devolve, por pulso, o giro
    do antebraço por quadro, para girar a mão junto (a orientação da mão em relação ao antebraço é preservada).
    """
    T = len(pose)
    t = np.arange(T)
    w = np.clip(np.minimum(t - ini, fim - t) / rampa, 0, 1)
    z = pose[..., 0] + 1j * pose[..., 1]
    giros = {}
    for o, c_, p_ in ((OMBRO_E, COTOVELO_E, PULSO_E), (OMBRO_D, COTOVELO_D, PULSO_D)):
        novo_inicio = z[:, o]
        ossos = [(b_, z[:, b_] - z[:, a_]) for a_, b_ in ((o, c_), (c_, p_))]  # vetores antes de girar
        for b_, v in ossos:
            u = v / np.abs(v)
            m = np.nanmean(u[ini:fim + 1])
            giro = (a - 1) * w * np.angle(u * np.conj(m / np.abs(m)))
            z[:, b_] = novo_inicio + v * np.exp(1j * giro)
            novo_inicio = z[:, b_]
        giros[p_] = np.nan_to_num(giro)
    pose[..., 0], pose[..., 1] = z.real, z.imag
    return giros


def perturbar_pontos(p, ident):
    """Aplica a identidade a um dicionário de pontos em pixels e devolve um novo dicionário."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    if ident.get('controle') or not ident.get('pontos'):
        return out
    q = ident['pontos']
    pose, lh, rh, face = out['pose'], out['lh'], out['rh'], out['face']
    xy = slice(0, 2)
    P = pose[..., xy].copy()
    pescoco = (P[:, OMBRO_E] + P[:, OMBRO_D]) / 2

    novo = P.copy()
    for o in (OMBRO_E, OMBRO_D):
        novo[:, o] = pescoco + (P[:, o] - pescoco) * q['largura_ombros']
    for q_, (o, c_, p_) in {'E': (OMBRO_E, COTOVELO_E, PULSO_E), 'D': (OMBRO_D, COTOVELO_D, PULSO_D)}.items():
        novo[:, c_] = novo[:, o] + (P[:, c_] - P[:, o]) * q['braco']
        novo[:, p_] = novo[:, c_] + (P[:, p_] - P[:, c_]) * q['antebraco']
    giros = {}
    if q.get('amplitude', 1.0) != 1.0:
        ini, fim = segmento_ativo(p)
        giros = _amplitude_bracos(novo, q['amplitude'], ini, fim)
    for qd in (QUADRIL_E, QUADRIL_D):
        novo[:, qd, 0] = pescoco[:, 0] + (P[:, qd, 0] - pescoco[:, 0]) * q['largura_ombros']
    # cabeça: escala em torno do nariz, presa ao pescoço
    nariz = P[:, NARIZ]
    for j in range(0, 11):
        novo[:, j] = nariz + (P[:, j] - nariz) * q['cabeca']
    f = face[..., xy]
    face[..., xy] = nariz[:, None] + (f - nariz[:, None]) * q['cabeca']
    face[..., 2] *= q['cabeca']
    # mãos: acompanham o novo pulso e mudam de tamanho em torno do próprio pulso
    for mao, pulso, dedos in ((lh, PULSO_E, (17, 19, 21)), (rh, PULSO_D, (18, 20, 22))):
        delta = novo[:, pulso] - P[:, pulso]
        base = mao[:, 0:1, xy]
        rel = (mao[..., xy] - base) * q['mao']
        g = giros.get(pulso, np.zeros(len(mao)))[:, None]
        rel = np.stack([rel[..., 0] * np.cos(g) - rel[..., 1] * np.sin(g), rel[..., 0] * np.sin(g) + rel[..., 1] * np.cos(g)], -1)
        mao[..., xy] = base + delta[:, None] + rel
        mao[..., 2] *= q['mao']
        for d_ in dedos:
            novo[:, d_] = P[:, d_] + delta
    pose[..., xy] = novo

    # escala global (distância da câmera) e deslocamento do espaço de sinalização
    centro = np.nanmedian(pescoco, axis=0)
    larg = np.nanmedian(np.linalg.norm(P[:, OMBRO_E] - P[:, OMBRO_D], axis=1))
    desloc = np.array([q['dx'], q['dy']]) * larg
    for arr in (pose, lh, rh, face):
        arr[..., xy] = centro + (arr[..., xy] - centro) * q['escala_global'] + desloc
        arr[..., 2] *= q['escala_global']
    return out


def aplicar_ritmo(p, ident):
    out = dict(p)
    if ident.get('controle') or not ident.get('ritmo'):
        return out
    tau = mapa_temporal(p['pose'].shape[0], ident['ritmo'], p.get('fps'))
    for k in ('pose', 'lh', 'rh', 'face'):
        out[k] = reamostrar(p[k], tau)
    return out


def nova_identidade_pontos(p, ident):
    """Proporções, espaço, amplitude e ritmo; é a estratégia de perturbação de pontos (e a entrada do SynLibras)."""
    return aplicar_ritmo(perturbar_pontos(p, ident), ident)
