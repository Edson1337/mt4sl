"""Extração de pontos de referência (MediaPipe Holistic), atributos para DTW e conversão para o formato OpenPose."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# índices do MediaPipe Pose
NARIZ, OMBRO_E, OMBRO_D, COTOVELO_E, COTOVELO_D, PULSO_E, PULSO_D, QUADRIL_E, QUADRIL_D = 0, 11, 12, 13, 14, 15, 16, 23, 24

# MediaPipe Pose (33) -> OpenPose BODY_25. Valores negativos indicam pontos sintetizados.
# Joelhos, tornozelos e pés ficam de fora: o PHOENIX é meio corpo e o MediaPipe os inventa abaixo da mesa.
_BODY25 = {0: 0, 2: 12, 3: 14, 4: 16, 5: 11, 6: 13, 7: 15, 9: 24, 12: 23, 15: 5, 16: 2, 17: 8, 18: 7}
# pontos do rosto do OpenPose (70) usados pelo SynLibras e seus equivalentes na malha do MediaPipe (478, com íris)
_FACE70 = {40: 153, 41: 144, 46: 373, 47: 380, 62: 13, 66: 14, 68: 468, 69: 473}
# cadeias dos dedos na mão de 21 pontos (mesma ordem no MediaPipe e no OpenPose)
_DEDOS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]


# ------------------------------------------------------------------ extração
def extrair(video, saida=None, complexidade=2, quadros=None, estatico=False):
    """Roda o MediaPipe Holistic em todos os quadros. Coordenadas normalizadas [0, 1]; NaN quando ausente."""
    import mediapipe as mp
    from .util import ler_video
    if quadros is None:
        quadros, fps = ler_video(video)
    else:
        fps = 30.0
    h, w = quadros[0].shape[:2]
    T = len(quadros)
    pose = np.full((T, 33, 4), np.nan, np.float32)
    lh = np.full((T, 21, 3), np.nan, np.float32)
    rh = np.full((T, 21, 3), np.nan, np.float32)
    face = np.full((T, 478, 3), np.nan, np.float32)
    with mp.solutions.holistic.Holistic(static_image_mode=estatico, model_complexity=complexidade,
                                        refine_face_landmarks=True) as hol:
        for t, q in enumerate(quadros):
            r = hol.process(q)
            if r.pose_landmarks:
                pose[t] = [(p.x, p.y, p.z, p.visibility) for p in r.pose_landmarks.landmark]
            if r.left_hand_landmarks:
                lh[t] = [(p.x, p.y, p.z) for p in r.left_hand_landmarks.landmark]
            if r.right_hand_landmarks:
                rh[t] = [(p.x, p.y, p.z) for p in r.right_hand_landmarks.landmark]
            if r.face_landmarks:
                n = len(r.face_landmarks.landmark)
                face[t, :n] = [(p.x, p.y, p.z) for p in r.face_landmarks.landmark]
    dados = dict(pose=pose, lh=lh, rh=rh, face=face, w=w, h=h, fps=fps)
    if saida:
        Path(saida).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(saida, **dados)
    return dados


def carregar(caminho):
    d = np.load(caminho)
    return {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}


def para_pixels(d):
    """Copia dos pontos em pixels (x*w, y*h; z escalado pela largura)."""
    e = np.array([d['w'], d['h'], d['w']], np.float32)
    out = dict(d)
    out['pose'] = d['pose'].copy()
    out['pose'][..., :3] *= e
    for k in ('lh', 'rh', 'face'):
        out[k] = d[k] * e
    out['_pixels'] = True
    return out


def de_pixels(p):
    """Inverso de para_pixels: volta às coordenadas normalizadas do MediaPipe (formato salvo em .npz)."""
    e = np.array([p['w'], p['h'], p['w']], np.float32)
    out = {k: v for k, v in p.items() if k != '_pixels'}
    out['pose'] = p['pose'].copy()
    out['pose'][..., :3] /= e
    for k in ('lh', 'rh', 'face'):
        out[k] = p[k] / e
    return out


# ------------------------------------------------------------------ atributos para DTW
def _angulo(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1 * v2, axis=-1) / np.where(n > 0, n, np.nan)
    return np.arccos(np.clip(cos, -1, 1))


def _mao(m):
    """15 ângulos articulares (rad/π) e normal da palma (3) por quadro; NaN se a mão não foi detectada."""
    ang = []
    for cad in _DEDOS:
        for k in range(1, 4):
            ang.append(_angulo(m[:, cad[k - 1]], m[:, cad[k]], m[:, cad[k + 1]]) / np.pi)
    ang = np.stack(ang, axis=1)
    n = np.cross(m[:, 5] - m[:, 0], m[:, 17] - m[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return np.concatenate([ang, n], axis=1)


def atributos(d, fps_alvo=15):
    """Vetor por quadro: cotovelos e pulsos relativos ao pescoço (escala = largura dos ombros) + forma das mãos.

    O resultado não depende das proporções do corpo nem da posição na imagem, só do movimento e da forma das mãos.
    """
    p = d if d.get('_pixels') else para_pixels(d)
    pose = p['pose'][..., :2]
    pescoco = (pose[:, OMBRO_E] + pose[:, OMBRO_D]) / 2
    larg = np.nanmedian(np.linalg.norm(pose[:, OMBRO_E] - pose[:, OMBRO_D], axis=1))
    larg = larg if np.isfinite(larg) and larg > 0 else 1.0
    pos = np.concatenate([(pose[:, j] - pescoco) / larg for j in (COTOVELO_E, COTOVELO_D, PULSO_E, PULSO_D)], axis=1)
    feat = np.concatenate([pos, _mao(p['lh']), _mao(p['rh'])], axis=1).astype(np.float32)
    passo = max(1, int(round(d['fps'] / fps_alvo)))
    return feat[::passo]


PESOS = np.array([1.0] * 8 + ([1.0] * 15 + [0.5] * 3) * 2, np.float32)


def segmento_ativo(d, margem=3, limiar=1.4):
    """Primeiro e último quadro em que alguma mão está acima do repouso (pulso perto do tronco superior)."""
    p = d if d.get('_pixels') else para_pixels(d)
    pose = p['pose'][..., :2]
    pescoco = (pose[:, OMBRO_E] + pose[:, OMBRO_D]) / 2
    larg = np.nanmedian(np.linalg.norm(pose[:, OMBRO_E] - pose[:, OMBRO_D], axis=1)) or 1.0
    alt = np.stack([(pose[:, PULSO_E, 1] - pescoco[:, 1]) / larg, (pose[:, PULSO_D, 1] - pescoco[:, 1]) / larg], 1)
    return _trecho(np.nanmin(alt, axis=1), margem, limiar)


def _trecho(alt, margem=3, limiar=1.4, subida=0.35, repouso_min=1.0):
    """Trecho ativo a partir da altura do pulso mais alto (em larguras de ombro abaixo dos ombros).

    O repouso é o percentil 90 da curva: no ASL Citizen as mãos descansam na mesa ou no colo, entre 1,1 e 1,3,
    abaixo do limiar fixo. Ativo = pulso pelo menos `subida` acima do repouso (e acima de `limiar`).
    """
    T = len(alt)
    rep = np.nanpercentile(alt, 90) if np.isfinite(alt).any() else np.nan
    if not np.isfinite(rep) or rep < repouso_min:  # sem repouso visível: o vídeo inteiro é sinal
        return 0, T - 1
    idx = np.where(alt < min(limiar, rep - subida))[0]
    if len(idx) == 0:
        return 0, T - 1
    return int(max(0, idx[0] - margem)), int(min(T - 1, idx[-1] + margem))


def classe_maos(d):
    """'0' para sinal de uma mão, '~0' para duas mãos (formato do SGNify/DexAvatar)."""
    p = d if d.get('_pixels') else para_pixels(d)
    pose = p['pose'][..., :2]
    ini, fim = segmento_ativo(d)
    energia = []
    for j in (PULSO_E, PULSO_D):
        tr = pose[ini:fim + 1, j]
        energia.append(np.nansum(np.linalg.norm(np.diff(tr, axis=0), axis=1)))
    e = np.array(energia)
    return '0' if e.min() < 0.3 * max(e.max(), 1e-6) else '~0'


# ------------------------------------------------------------------ recorte e OpenPose
def caixa_tronco(d, escala=3.0):
    """Caixa quadrada no enquadramento do PHOENIX: meio corpo, cabeça perto do topo, lado = escala x ombros.

    Depende só de ombros e nariz (medianas do vídeo), então foto e vídeo saem na mesma escala,
    mesmo que as mãos subam acima da cabeça (essas saem do quadro, como no PHOENIX).
    """
    p = d if d.get('_pixels') else para_pixels(d)
    pose = p['pose'][..., :2]
    larg = np.nanmedian(np.linalg.norm(pose[:, OMBRO_E] - pose[:, OMBRO_D], axis=1))
    cx = np.nanmedian((pose[:, OMBRO_E, 0] + pose[:, OMBRO_D, 0]) / 2)
    topo = np.nanmedian(pose[:, NARIZ, 1]) - 0.7 * larg  # topo da cabeça fica ~0,5 acima do nariz
    lado = escala * larg
    return float(cx - lado / 2), float(topo), float(lado)


def recortar(img, caixa, tam=260):
    """Recorta a caixa e redimensiona para tam x tam. Fora da imagem: cor mediana da borda (replicar cria listras)."""
    import cv2
    x0, y0, lado = caixa
    M = np.array([[tam / lado, 0, -x0 * tam / lado], [0, tam / lado, -y0 * tam / lado]], np.float32)
    borda = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    cor = tuple(int(c) for c in np.median(borda, axis=0))
    return cv2.warpAffine(img, M, (tam, tam), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=cor)


def para_openpose(p, t, caixa, tam=260):
    """Quadro t (pontos em pixels) no formato JSON do OpenPose, em coordenadas do recorte tam x tam.

    A ordem das chaves importa: o SynLibras monta os canais na ordem pose, rosto, mão esquerda, mão direita.
    """
    x0, y0, lado = caixa
    s = tam / lado

    def xy(v):
        return (float((v[0] - x0) * s), float((v[1] - y0) * s))

    pose = p['pose'][t]
    corpo = np.zeros((25, 3), np.float32)
    for op, mp_ in _BODY25.items():
        if np.isfinite(pose[mp_, 0]):
            corpo[op] = (*xy(pose[mp_]), float(pose[mp_, 3]))
    for op, (a, b) in {1: (OMBRO_E, OMBRO_D), 8: (QUADRIL_E, QUADRIL_D)}.items():
        if np.isfinite(pose[a, 0]) and np.isfinite(pose[b, 0]):
            m = (pose[a] + pose[b]) / 2
            corpo[op] = (*xy(m), float(min(pose[a, 3], pose[b, 3])))
    rosto = np.zeros((70, 3), np.float32)
    f = p['face'][t]
    for op, mp_ in _FACE70.items():
        if np.isfinite(f[mp_, 0]):
            rosto[op] = (*xy(f[mp_]), 1.0)

    def mao(m):
        out = np.zeros((21, 3), np.float32)
        if np.isfinite(m[:, 0]).all():
            for i in range(21):
                out[i] = (*xy(m[i]), 1.0)
        return out

    return {'version': 1.3, 'people': [{
        'person_id': [-1],
        'pose_keypoints_2d': corpo.ravel().tolist(),
        'face_keypoints_2d': rosto.ravel().tolist(),
        'hand_left_keypoints_2d': mao(p['lh'][t]).ravel().tolist(),
        'hand_right_keypoints_2d': mao(p['rh'][t]).ravel().tolist(),
    }]}
