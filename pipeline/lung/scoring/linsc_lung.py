"""Linear sc baseline of the lung figures (module; imported by the scripts of step 7 of
methods/6_01_lung_dataset_pairs_training_prediction.md, steps 3, 4 and 8 of methods/6_02_lung_change_accuracy_composition_states.md
and steps 2 and 5 of methods/6_03_lung_maps_pairing_weight_niche_embedding.md).

Per gene, a least-squares line of expression against stage along the training pairs (stage coordinate 0, 1, 2, 3 for AAH, AIS, MIA,
LUAD): shared slope beta_g = sum(du * dx_g) / sum(du^2); each source spot keeps its own intercept, so it is predicted as
x + beta_g * (u_target - u_source). No neighbour input and no target label. Two fits, by evaluation level: `pooled` (all training
pairs) for population scores and maps; `per cell type` (pairs whose source spot has that cell type, at least 50 pairs, else the
pooled slope) for scores per source cell type. load() returns both predictions for the 24,000 test pairs and caches them.

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/
Output  $DEVO_PAPER_WORK/lung/tables/lung/linsc_test_preds.npz (cache)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, json
import numpy as np, pandas as pd

R = os.path.join(WORK, 'datasets/lung_moscot_npy')
CACHE = os.path.join(WORK, 'tables/lung/linsc_test_preds.npz')


def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE); return {'pooled': z['pooled'], 'per cell type': z['per_cell_type']}
    meta = json.load(open(f'{R}/meta.json')); CTS = meta['celltypes']
    X = np.load(f'{R}/X.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet')
    ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
    tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}; te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 's0', 's1', 'ct0']}
    du = (tr['s1'] - tr['s0']).astype(np.float32); dX = np.asarray(X[tr['i1']]) - np.asarray(X[tr['i0']]); c0 = ct_all[tr['i0']]
    B_pool = (du[:, None] * dX).sum(0) / (du ** 2).sum()
    B_ct = {c: (du[c0 == c, None] * dX[c0 == c]).sum(0) / (du[c0 == c] ** 2).sum() for c in np.unique(c0) if (c0 == c).sum() >= 50}
    src = np.asarray(X[te['i0']]).astype(np.float32); dt = (te['s1'] - te['s0']).astype(np.float32)[:, None]
    out = {'pooled': src + dt * B_pool, 'per cell type': src + dt * np.stack([B_ct.get(c, B_pool) for c in te['ct0']])}
    np.savez(CACHE, pooled=out['pooled'], per_cell_type=out['per cell type']); return out
