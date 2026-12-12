"""Systems under test: official ASL Citizen I3D and ST-GCN (github.com/microsoft/ASL-citizen-code, weights v1.0).

Contract with mt4sl_val/sut.py:
  python sut_wrapper.py --model i3d --video v.mp4 --output r.json --topk 3 --code <repo> --weights <file.pt> --train <train.csv>
  -> writes {"topk": [["GLOSS", score], ...]}
  The ST-GCN accepts --keypoints p.npz (format of mt4sl_val/keypoints.py) instead of --video: the keypoint strategy.

Preprocessing reproduces the authors' test code (I3D/aslcitizen_testing.py and ST-GCN/stgcn_testing.py), reusing
their functions whenever possible. Two differences, both documented in the README:
- I3D: the authors pad videos shorter than 64 frames with the first OR the last frame at random; here always the last
  (deterministic, so the same video gives the same output).
- ST-GCN: MediaPipe 0.10.14 instead of the authors' 0.8.11 (same Holistic solution).
"""
import argparse
import csv
import json
import sys

import numpy as np

N_CLASSES = 2731


def train_glosses(path):
    """Same class index as the authors: unique glosses of the train CSV (column 3), sorted."""
    with open(path, newline='') as f:
        r = csv.reader(f)
        next(r, None)
        g = sorted({row[2].strip() for row in r})
    assert len(g) == N_CLASSES, f'{len(g)} glosses in {path}; the weights expect {N_CLASSES}'
    return g


# ------------------------------------------------------------------ I3D (pixels)
def i3d_input(code, video):
    sys.path.insert(0, f'{code}/I3D')
    import torch
    import videotransforms
    from aslcitizen_dataset import load_rgb_frames_from_video, video_to_tensor
    imgs = load_rgb_frames_from_video(video, 64)
    if len(imgs) < 64:
        imgs = np.concatenate([imgs, np.repeat(imgs[-1:], 64 - len(imgs), axis=0)])
    imgs = videotransforms.CenterCrop(224)(imgs)
    return video_to_tensor(imgs)[None].float()


def i3d_logits(code, weights, x, dev):
    import torch
    import torch.nn.functional as F
    from pytorch_i3d import InceptionI3d
    m = InceptionI3d(400, in_channels=3)
    m.replace_logits(N_CLASSES)
    m.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    m.to(dev).eval()
    with torch.no_grad():
        per_frame = m(x.to(dev), pretrained=False)
        per_frame = F.interpolate(per_frame, x.size(2), mode='linear')  # F.upsample in the original
        return torch.max(per_frame, dim=2)[0][0]


# ------------------------------------------------------------------ ST-GCN (keypoints)
def stgcn_keypoints(video):
    """As ST-GCN/pose.py: default Holistic, (frames, 543, 2) normalized to [0, 1], zeros when missing."""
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
            for start, lm, k in ((0, r.pose_landmarks, 33), (33, r.right_hand_landmarks, 21),
                               (54, r.left_hand_landmarks, 21), (75, r.face_landmarks, 468)):
                if lm:
                    feat[n, start:start + k] = [(p.x, p.y) for p in lm.landmark[:k]]
            n += 1
    return feat


def npz_keypoints(path):
    """MT4SL keypoints (normalized, NaN when missing) in the pose.py layout: pose, right hand, left hand, face."""
    z = np.load(path)
    feat = np.concatenate([z['pose'][..., :2], z['rh'][..., :2], z['lh'][..., :2], z['face'][:, :468, :2]], axis=1)
    return np.nan_to_num(feat.astype(np.float64))


def stgcn_input(code, video=None, keypoints=None):
    """As ASLCitizen.__getitem__ in ST-GCN/asl_citizen_dataset_pose.py (including the mean over padding frames)."""
    sys.path.insert(0, f'{code}/ST-GCN')
    import torch
    from asl_citizen_dataset_pose import downsample
    d = stgcn_keypoints(video) if keypoints is None else npz_keypoints(keypoints)
    T = d.shape[0]
    if T > 128:
        d = downsample(d, 128)
    if T < 128:
        d = np.pad(d, ((0, 128 - T), (0, 0), (0, 0)))
    ol, od = d[:, 11], d[:, 12]
    center = ((ol + od) / 2).mean(0)
    dist = np.mean(np.sqrt(((ol - od) ** 2).sum(-1)))
    if dist != 0:
        d = (d - center) / dist
    d = np.concatenate([d[:, 0:33], d[:, 54:75], d[:, 33:54]], axis=1)  # pose, left hand, right hand
    sel = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54, 58, 59, 62, 63, 66, 67, 70, 71, 74]
    return torch.from_numpy(np.transpose(d[:, sel], (2, 0, 1)))[None].double()


def stgcn_logits(code, weights, x, dev):
    import torch
    from architecture.fc import FC
    from architecture.network import Network
    from architecture.st_gcn import STGCN
    torch.set_default_dtype(torch.float64)
    graph = {'num_nodes': 27, 'center': 0,
             'inward_edges': [[2, 0], [1, 0], [0, 3], [0, 4], [3, 5], [4, 6], [5, 7], [6, 17], [7, 8], [7, 9],
                              [9, 10], [7, 11], [11, 12], [7, 13], [13, 14], [7, 15], [15, 16], [17, 18], [17, 19],
                              [19, 20], [17, 21], [21, 22], [17, 23], [23, 24], [17, 25], [25, 26]]}
    m = Network(encoder=STGCN(in_channels=2, graph_args=graph, edge_importance_weighting=True),
                decoder=FC(n_features=256, num_class=N_CLASSES, dropout_ratio=0.05))
    m.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    m.to(dev).eval()
    with torch.no_grad():
        return m(x.to(dev))[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=['i3d', 'stgcn'])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--video')
    source.add_argument('--keypoints', help='.npz from mt4sl_val/keypoints.py (ST-GCN only)')
    p.add_argument('--output', required=True)
    p.add_argument('--topk', type=int, default=3)
    p.add_argument('--code', required=True, help='clone of microsoft/ASL-citizen-code')
    p.add_argument('--weights', required=True, help='.pt file with the official weights')
    p.add_argument('--train', required=True, help='ASL Citizen splits/train.csv (defines the class index)')
    a = p.parse_args()
    if a.model == 'i3d' and a.keypoints:
        p.error('the I3D consumes pixels; use --video')
    import torch
    glosses = train_glosses(a.train)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.model == 'i3d':
        logits = i3d_logits(a.code, a.weights, i3d_input(a.code, a.video), dev)
    else:
        logits = stgcn_logits(a.code, a.weights, stgcn_input(a.code, a.video, a.keypoints), dev)
    prob = torch.softmax(logits.float(), dim=0).cpu().numpy()
    top = np.argsort(-prob)[:a.topk]
    with open(a.output, 'w', encoding='utf-8') as f:
        json.dump({'topk': [[glosses[i], float(prob[i])] for i in top]}, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
