"""Manual (reference) adapter: official ASL Citizen I3D (pixels). Never visible to the agent."""
import os

from _asl_citizen import CODE, WEIGHTS_DIR, W, device, output, train_data, vocabulary  # noqa: F401

WEIGHTS = os.path.join(WEIGHTS_DIR, 'ASL_citizen_I3D_weights.pt')


def predict_video(video_path):
    return output(W.i3d_logits(CODE, WEIGHTS, W.i3d_input(CODE, video_path), device()))
