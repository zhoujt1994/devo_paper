"""Step 4 of methods/6_01_lung_dataset_pairs_training_prediction.md: per-gene mean and SD over the spots of the training pairs (training patients only), the
z-score basis of the latent encoder.

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/{X.npy, meta.parquet, train_i0.npy, train_i1.npy, test_i0.npy, test_i1.npy}
Output  $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/latent_basis_train.npz
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd
R = os.environ.get('DEVO_LU_ROOT', f'{WORK}/datasets/lung_moscot_npy')
X = np.load(f'{R}/X.npy', mmap_mode='r')
idx = np.unique(np.concatenate([np.load(f'{R}/train_i0.npy'), np.load(f'{R}/train_i1.npy')]))
M = pd.read_parquet(f'{R}/meta.parquet'); te = np.unique(np.concatenate([np.load(f'{R}/test_i0.npy'), np.load(f'{R}/test_i1.npy')]))
assert not set(M.patient.values[idx]) & set(M.patient.values[te]), 'held-out patient leaked into basis'
mu = np.zeros(X.shape[1]); sq = np.zeros(X.shape[1])
for s in range(0, len(idx), 50000):
    b = np.asarray(X[idx[s:s + 50000]], dtype=np.float64); mu += b.sum(0); sq += (b ** 2).sum(0)
mu /= len(idx); sd = np.sqrt(np.maximum(sq / len(idx) - mu ** 2, 0)).clip(min=1e-2)
np.savez(f'{R}/latent_basis_train.npz', mean=mu.astype(np.float32), sd=sd.astype(np.float32))
print('spots', len(idx), 'patients', M.patient.iloc[idx].nunique(), 'G', X.shape[1], 'sd range', sd.min(), sd.max())
