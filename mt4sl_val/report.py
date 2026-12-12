"""Summary per strategy and plots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def summary(df: pd.DataFrame, cfg) -> pd.DataFrame:
    df = df.copy()
    df['type'] = np.where(df['identity'] == 'control', 'control', 'new identity')
    cols = {'n': ('video', 'count'), 'mean_time_s': ('total_time_s', 'mean'),
            'C1_keypoints': ('C1_keypoints', 'mean'), 'C1_latent': ('C1_latent', 'mean'), 'C2': ('C2', 'mean')}
    for part in ('C2_dtw', 'C2_gloss', 'C2_hands'):
        if part in df:
            cols[part] = (part, 'mean')
    for n, s in cfg['sut'].items():
        if s.get('enabled') and f'C3_{n}' in df:
            cols[f'C3_{n}'] = (f'C3_{n}', 'mean')
            cols[f'{n}_in_top3'] = (f'{n}_in_top3', 'mean')
            cols[f'valid_{n}'] = (f'valid_{n}', 'mean')
    return df.groupby(['strategy', 'type']).agg(**cols).round(3)


def plots(df, dist, lim, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(dist['natural_variation'], bins=30, alpha=0.5, label='natural variation (train)', density=True)
    for st, g in df.groupby('strategy'):
        ax.hist(g['d_preservation'].dropna(), bins=20, alpha=0.5, label=f'{st}: generated vs seed', density=True)
    ax.axvline(lim['c2_preservation_max'], color='k', ls='--', label='C2 threshold')
    ax.set_xlabel('DTW (sign features)')
    ax.legend(fontsize=8)
    ax.set_title('C2: sign preservation')
    fig.tight_layout()
    out.append(folder / 'c2_preservation.png')
    fig.savefig(out[-1], dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(dist['novelty_keypoints_seen'], bins=30, alpha=0.5, label='train videos (seen)', density=True)
    ax.hist(dist['novelty_keypoints_gold'], bins=20, alpha=0.5, label='gold standard (held-out signers)', density=True)
    for st, g in df[df.identity != 'control'].groupby('strategy'):
        ax.hist(g['d_novelty_keypoints'].dropna(), bins=20, alpha=0.5, label=f'{st}: new identities', density=True)
    ax.axvline(lim['c1_keypoints_min'], color='k', ls='--', label='C1 threshold')
    ax.set_xlabel('distance to nearest train video (keypoint input)')
    ax.legend(fontsize=8)
    ax.set_title('C1: novelty for keypoint models')
    fig.tight_layout()
    out.append(folder / 'c1_novelty_keypoints.png')
    fig.savefig(out[-1], dpi=150)
    plt.close(fig)
    return out
