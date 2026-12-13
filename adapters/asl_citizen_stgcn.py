"""Manual (reference) adapter: official ASL Citizen ST-GCN (keypoints). Never visible to the agent."""
import os

from _asl_citizen import CODE, WEIGHTS_DIR, W, device, output, train_data, vocabulary  # noqa: F401

WEIGHTS = os.path.join(WEIGHTS_DIR, 'ASL_citizen_stgcn_weights.pt')


def predict_video(video_path):
    return output(W.stgcn_logits(CODE, WEIGHTS, W.stgcn_input(CODE, video_path), device()))


def predict_keypoints(npz_path):
    return output(W.stgcn_logits(CODE, WEIGHTS, W.stgcn_input(CODE, keypoints=npz_path), device()))


def normalize(npz_path):
    """The model's input space (C, T, V) as nested lists: shoulder-centred, shoulder-width scaled, 27 points."""
    return W.stgcn_input(CODE, keypoints=npz_path)[0].tolist()
