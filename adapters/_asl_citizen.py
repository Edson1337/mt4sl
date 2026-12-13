"""Shared helpers of the manual (reference) adapters for the official ASL Citizen models.

They reuse sut_wrapper.py, the code validated in the feasibility study, so the reference adapters reproduce its
numbers. Paths come from environment variables, with the same defaults as config.yaml.
"""
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sut_wrapper as W  # noqa: E402

CODE = os.path.expanduser(os.environ.get('ASL_CITIZEN_CODE', '~/tools/ASL-citizen-code'))
WEIGHTS_DIR = os.path.expanduser(os.environ.get('ASL_CITIZEN_WEIGHTS', '~/tools/asl_citizen_weights'))
TRAIN = os.path.expanduser(os.environ.get('ASL_CITIZEN_TRAIN', '~/data/ASL_Citizen/splits/train.csv'))
TOPK = 5


def device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def output(logits):
    import numpy as np
    import torch
    prob = torch.softmax(logits.float(), dim=0).cpu().numpy()
    glosses = W.train_glosses(TRAIN)
    return {'topk': [[glosses[i], float(prob[i])] for i in np.argsort(-prob)[:TOPK]]}


def vocabulary():
    return W.train_glosses(TRAIN)


def train_data():
    with open(TRAIN, newline='', encoding='utf-8') as f:
        return [{'video': r['Video file'], 'gloss_or_sequence': r['Gloss'], 'signer': r['Participant ID']}
                for r in csv.DictReader(f)]
