"""Step 1 of methods/5_01_aging_atlas_registration_pairs.md: per-gene mean and SD of the base store (training sections of step 1 of methods/5_01_*.md), the z-score basis of the
latent encoder. Step 3 of methods/5_01_*.md links this file into its store; step 4 of methods/5_01_*.md computes the basis again for the held-out list of the paper, and that
later file is the one that the models of the paper use.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/{X.npy, meta.json, meta.parquet}   (step 1 of methods/5_01_*.md)
Output  $DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/latent_basis_train.npz
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd
R = os.environ.get('DEVO_AG_ROOT', f'{WORK}/datasets/aging_moscot_npy')
X = np.load(f'{R}/X.npy', mmap_mode='r'); meta = json.load(open(f'{R}/meta.json'))
idx = np.where(~pd.read_parquet(f'{R}/meta.parquet', columns=['mouse_id']).mouse_id.isin(meta['heldout_sections']).values)[0]
mu = np.zeros(X.shape[1]); sq = np.zeros(X.shape[1])
for s in range(0, len(idx), 100000):
    b = np.asarray(X[idx[s:s + 100000]], dtype=np.float64); mu += b.sum(0); sq += (b ** 2).sum(0)
mu /= len(idx); sd = np.sqrt(np.maximum(sq / len(idx) - mu ** 2, 0)).clip(min=1e-2)
np.savez(f'{R}/latent_basis_train.npz', mean=mu.astype(np.float32), sd=sd.astype(np.float32))
print('cells', len(idx), 'G', X.shape[1], 'sd range', sd.min().round(4), sd.max().round(3))
