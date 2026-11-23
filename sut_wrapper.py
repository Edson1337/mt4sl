"""Modelos sob teste: I3D e ST-GCN oficiais do ASL Citizen (github.com/microsoft/ASL-citizen-code, pesos v1.0).

Contrato com o ambiente de validação (mt4sl_val/sut.py):
  python sut_wrapper.py --modelo i3d --video v.mp4 --saida r.json --topk 3 --codigo <repo> --pesos <arquivo.pt> --treino <train.csv>
  -> grava {"topk": [["GLOSA", score], ...]}
  ST-GCN aceita --pontos p.npz (formato de mt4sl_val/pontos.py) no lugar de --video: é a estratégia de pontos.

O pré-processamento reproduz o teste dos autores (I3D/aslcitizen_testing.py e ST-GCN/stgcn_testing.py), reaproveitando
as funções do repositório deles sempre que possível. Duas diferenças, ambas registradas no README:
- I3D: os autores completam vídeos com menos de 64 quadros repetindo o primeiro OU o último ao acaso; aqui, sempre o último
  (determinístico, para o mesmo vídeo dar a mesma saída).
- ST-GCN: MediaPipe 0.10.14 do ambiente mt4sl em vez do 0.8.11 usado pelos autores (mesma solução Holistic).
"""
import argparse
import csv
import json
import sys

import numpy as np

N_CLASSES = 2731


def glosas_treino(caminho):
    """Mesmo índice de classes dos autores: glosas únicas do CSV de treino (coluna 3), ordenadas."""
    with open(caminho, newline='') as f:
        r = csv.reader(f)
        next(r, None)
        g = sorted({row[2].strip() for row in r})
    assert len(g) == N_CLASSES, f'{len(g)} glosas em {caminho}; os pesos esperam {N_CLASSES}'
    return g


# ------------------------------------------------------------------ I3D (pixels)
def entrada_i3d(codigo, video):
    sys.path.insert(0, f'{codigo}/I3D')
    import torch
    import videotransforms
    from aslcitizen_dataset import load_rgb_frames_from_video, video_to_tensor
    imgs = load_rgb_frames_from_video(video, 64)
    if len(imgs) < 64:
        imgs = np.concatenate([imgs, np.repeat(imgs[-1:], 64 - len(imgs), axis=0)])
    imgs = videotransforms.CenterCrop(224)(imgs)
    return video_to_tensor(imgs)[None].float()


def logits_i3d(codigo, pesos, x, dev):
    import torch
    import torch.nn.functional as F
    from pytorch_i3d import InceptionI3d
    m = InceptionI3d(400, in_channels=3)
    m.replace_logits(N_CLASSES)
    m.load_state_dict(torch.load(pesos, map_location='cpu', weights_only=True))
    m.to(dev).eval()
    with torch.no_grad():
        por_quadro = m(x.to(dev), pretrained=False)
        por_quadro = F.interpolate(por_quadro, x.size(2), mode='linear')  # F.upsample do original
        return torch.max(por_quadro, dim=2)[0][0]


# ------------------------------------------------------------------ ST-GCN (pontos)
def pontos_stgcn(video):
    """Igual ao ST-GCN/pose.py: Holistic padrão, (quadros, 543, 2) normalizado em [0, 1], zeros quando ausente."""
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(video)
    feat = np.zeros((int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 543, 2))
    n = 0
    with mp.solutions.holistic.Holistic(static_image_mode=False, min_detection_confidence=0.5) as hol:
        while n < len(feat):
            ok, img = cap.read()
            if not ok:
                break
            r = hol.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            for ini, lm, k in ((0, r.pose_landmarks, 33), (33, r.right_hand_landmarks, 21),
                               (54, r.left_hand_landmarks, 21), (75, r.face_landmarks, 468)):
                if lm:
                    feat[n, ini:ini + k] = [(p.x, p.y) for p in lm.landmark[:k]]
            n += 1
    return feat


def pontos_npz(caminho):
    """Pontos do MT4SL (normalizados, NaN quando ausentes) no layout de pose.py: pose, mão direita, mão esquerda, rosto."""
    z = np.load(caminho)
    feat = np.concatenate([z['pose'][..., :2], z['rh'][..., :2], z['lh'][..., :2], z['face'][:, :468, :2]], axis=1)
    return np.nan_to_num(feat.astype(np.float64))


def entrada_stgcn(codigo, video=None, pontos=None):
    """Igual ao ASLCitizen.__getitem__ de ST-GCN/asl_citizen_dataset_pose.py (inclusive a média sobre os quadros de padding)."""
    sys.path.insert(0, f'{codigo}/ST-GCN')
    import torch
    from asl_citizen_dataset_pose import downsample
    d = pontos_stgcn(video) if pontos is None else pontos_npz(pontos)
    T = d.shape[0]
    if T > 128:
        d = downsample(d, 128)
    if T < 128:
        d = np.pad(d, ((0, 128 - T), (0, 0), (0, 0)))
    ol, od = d[:, 11], d[:, 12]
    centro = ((ol + od) / 2).mean(0)
    dist = np.mean(np.sqrt(((ol - od) ** 2).sum(-1)))
    if dist != 0:
        d = (d - centro) / dist
    d = np.concatenate([d[:, 0:33], d[:, 54:75], d[:, 33:54]], axis=1)  # pose, mão esquerda, mão direita
    sel = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54, 58, 59, 62, 63, 66, 67, 70, 71, 74]
    return torch.from_numpy(np.transpose(d[:, sel], (2, 0, 1)))[None].double()


def logits_stgcn(codigo, pesos, x, dev):
    import torch
    from architecture.fc import FC
    from architecture.network import Network
    from architecture.st_gcn import STGCN
    torch.set_default_dtype(torch.float64)
    grafo = {'num_nodes': 27, 'center': 0,
             'inward_edges': [[2, 0], [1, 0], [0, 3], [0, 4], [3, 5], [4, 6], [5, 7], [6, 17], [7, 8], [7, 9],
                              [9, 10], [7, 11], [11, 12], [7, 13], [13, 14], [7, 15], [15, 16], [17, 18], [17, 19],
                              [19, 20], [17, 21], [21, 22], [17, 23], [23, 24], [17, 25], [25, 26]]}
    m = Network(encoder=STGCN(in_channels=2, graph_args=grafo, edge_importance_weighting=True),
                decoder=FC(n_features=256, num_class=N_CLASSES, dropout_ratio=0.05))
    m.load_state_dict(torch.load(pesos, map_location='cpu', weights_only=True))
    m.to(dev).eval()
    with torch.no_grad():
        return m(x.to(dev))[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modelo', required=True, choices=['i3d', 'stgcn'])
    fonte = p.add_mutually_exclusive_group(required=True)
    fonte.add_argument('--video')
    fonte.add_argument('--pontos', help='.npz de mt4sl_val/pontos.py (só ST-GCN)')
    p.add_argument('--saida', required=True)
    p.add_argument('--topk', type=int, default=3)
    p.add_argument('--codigo', required=True, help='clone de microsoft/ASL-citizen-code')
    p.add_argument('--pesos', required=True, help='arquivo .pt dos pesos oficiais')
    p.add_argument('--treino', required=True, help='splits/train.csv do ASL Citizen (define o índice das classes)')
    a = p.parse_args()
    if a.modelo == 'i3d' and a.pontos:
        p.error('o I3D consome pixels; use --video')
    import torch
    glosas = glosas_treino(a.treino)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.modelo == 'i3d':
        logits = logits_i3d(a.codigo, a.pesos, entrada_i3d(a.codigo, a.video), dev)
    else:
        logits = logits_stgcn(a.codigo, a.pesos, entrada_stgcn(a.codigo, a.video, a.pontos), dev)
    prob = torch.softmax(logits.float(), dim=0).cpu().numpy()
    top = np.argsort(-prob)[:a.topk]
    with open(a.saida, 'w', encoding='utf-8') as f:
        json.dump({'topk': [[glosas[i], float(prob[i])] for i in top]}, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
