"""ASL Citizen sample: seeds (train), train references and gold standard (test, held-out signers)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _read_split(cfg, name):
    a = cfg['asl_citizen']
    df = pd.read_csv(Path(cfg['paths']['asl_citizen']) / a['splits'][name])
    c = a['columns']
    df = df.rename(columns={c['participant']: 'participant', c['video']: 'video', c['gloss']: 'gloss'})
    missing = {'participant', 'video', 'gloss'} - set(df.columns)
    if missing:
        raise KeyError(f'Missing columns in {name}: {missing}. Adjust asl_citizen.columns in config.yaml.')
    df['split'] = name
    df['video_id'] = df['video'].map(lambda v: Path(str(v)).stem)
    df['path'] = df['video'].map(lambda v: str(Path(cfg['paths']['asl_citizen']) / a['videos'] / str(v)))
    return df[['video_id', 'participant', 'gloss', 'split', 'path']]


def build_sample(cfg) -> pd.DataFrame:
    """Manifest with a 'role' column (seed, train_reference, gold_standard).

    The draw order is the same as in the feasibility run, so the same random_seed gives the same sample.
    """
    p = cfg['sample']
    rng = np.random.default_rng(p['random_seed'])
    tr, te = _read_split(cfg, 'train'), _read_split(cfg, 'test')

    n_tr = tr.groupby('gloss')['participant'].nunique()
    n_te = te.groupby('gloss')['participant'].nunique()
    eligible = sorted(set(n_tr[n_tr >= p['seeds_per_gloss']].index) & set(n_te[n_te >= p['gold_standard_per_gloss']].index))
    if p.get('glosses'):
        glosses = [g for g in p['glosses'] if g in eligible]
        if len(glosses) < len(p['glosses']):
            print('Warning: glosses without enough videos were skipped:', sorted(set(p['glosses']) - set(glosses)))
    else:
        glosses = list(rng.choice(eligible, size=min(p['n_glosses'], len(eligible)), replace=False))

    rows = []
    for g in sorted(glosses):
        tg = tr[tr.gloss == g].sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        seeds = tg.drop_duplicates('participant').head(p['seeds_per_gloss'])  # one video per signer
        refs = tg.head(p['max_train_references_per_gloss'])
        refs = pd.concat([refs, seeds]).drop_duplicates('video_id')  # seeds are also train references
        gold = te[te.gloss == g].sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        gold = gold.drop_duplicates('participant').head(p['gold_standard_per_gloss'])
        for _, r in refs.iterrows():
            rows.append({**r, 'role': 'seed' if r.video_id in set(seeds.video_id) else 'train_reference'})
        for _, r in gold.iterrows():
            rows.append({**r, 'role': 'gold_standard'})
    df = pd.DataFrame(rows)
    df['exists'] = df.path.map(lambda c: Path(c).exists())
    return df.reset_index(drop=True)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index='gloss', columns='role', values='video_id', aggfunc='count', fill_value=0)


def extract_from_zip(cfg, zip_path, man: pd.DataFrame | None = None) -> int:
    """Extract only what is needed from the ASL Citizen zip: the splits (no `man`) or the missing manifest videos.

    Members are matched by path suffix, so it works with or without a root folder inside the zip.
    Returns how many files were extracted.
    """
    import shutil
    import zipfile
    root, a = Path(cfg['paths']['asl_citizen']), cfg['asl_citizen']
    if man is None:
        targets = {str(Path(rel)): root / rel for rel in a['splits'].values() if not (root / rel).exists()}
    else:
        missing = man[~man.path.map(lambda c: Path(c).exists())]
        targets = {str(Path(a['videos']) / Path(c).name): Path(c) for c in missing.path}
    if not targets:
        return 0
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            key = next((k for k in targets if m == k or m.endswith('/' + k)), None)
            if key is None:
                continue
            dest = targets.pop(key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(dest, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            n += 1
            if not targets:
                break
    if targets:
        print(f'Warning: {len(targets)} files are not in the zip, e.g. {next(iter(targets))}')
    return n
