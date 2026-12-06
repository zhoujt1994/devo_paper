"""Step 4 of methods/5_03_aging_change_accuracy_single_genes.md: accuracy of spatial maps of the top 16 age genes along the two long rollouts (Figure 5F, S14D).

For every step, model and dumped gene (per-cell values of 8,000 start cells, step 3 of methods/5_02_*.md), the real section of that age is mapped into
the frame of the start section by inverting the chained registrations. Predicted values (at the positions of the start cells) and
real values (at the mapped positions) are averaged on a 200 um grid; the map r is the Pearson r over grid squares that hold at
least 3 cells of each. The cells to draw are stored for every step and model (8,000 real cells per section, seed 1).

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy, xy.npy, meta.json, meta.parquet, registration.csv};
        results/aging_rollout_h5ct/aging_h5ct_latent_{sp,nosp}_ot50/rollout_dump.pkl (step 3 of methods/5_02_*.md); tables/aging/linsc_rollout_dump.pkl (step 2 of methods/5_03_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/aging/{c_spatial_r.csv, c_maps_long.npz}   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json, pickle
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.chdir(WORK)
import numpy as np, pandas as pd

R = os.path.join(WORK, 'datasets/aging_h5ct_fwd'); IN = 'results/aging_rollout_h5ct'; OUT = 'tables/aging'
META = json.load(open(f'{R}/meta.json')); GENES = META['genes']; secs = pd.DataFrame(META['sections']).T; AGE = secs.age.astype(float).to_dict()
X = np.load(f'{R}/X.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); mouse = M.mouse_id.astype(str).values
REG = pd.read_csv(f'{R}/registration.csv'); REG['src'] = REG.src.astype(str); REG['tgt'] = REG.tgt.astype(str)
ARM = {'DEVO spatial': 'sp_ot50', 'DEVO no-spatial': 'nosp_ot50', 'LR': 'sp_ot50'}
KEY = {'DEVO spatial': 'DEVO aging_h5ct_latent_sp_ot50 EMA rollout', 'DEVO no-spatial': 'DEVO aging_h5ct_latent_nosp_ot50 EMA rollout', 'LR': 'LR rollout',
       'Linear sc': 'Linear sc rollout'}                                       # Linear sc: pooled fit per cell (prep_linsc_aging.py)
D = {k: pickle.load(open(f'{IN}/aging_h5ct_latent_{a}/rollout_dump.pkl', 'rb')) for k, a in ARM.items()}
D['Linear sc'] = pickle.load(open(f'{OUT}/linsc_rollout_dump.pkl', 'rb'))
DG = D['DEVO spatial']['genes']; gi = [GENES.index(g) for g in DG]
LONG = {'7': ['11', '14', '19', '30', '33', '38', '42', '46'], '57': ['61', '70', '75', '80', '86', '93']}
BIN, MINC = 200.0, 3
reg = lambda s, t: (lambda r: (np.array([[r.A00, r.A01], [r.A10, r.A11]]), np.array([r.t0, r.t1])))(REG[(REG.src == s) & (REG.tgt == t)].iloc[0])

def grid(xy, V, lo):
    k = np.floor((xy - lo) / BIN).astype(int); key = k[:, 0] * 100000 + k[:, 1]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    S = np.zeros((len(u), V.shape[1])); np.add.at(S, inv, V); return u, S / cnt[:, None], cnt

rows, out = [], {}
rng = np.random.RandomState(1)
for start, path in LONG.items():
    sub = D['DEVO spatial'][start]['sub_idx']; xy0 = np.asarray(XY[sub], float); lo = xy0.min(0) - 1
    out[f'{start}|xy'] = xy0; out[f'{start}|start'] = np.asarray(X[sub])[:, gi]
    chain, prev = [], start
    for s in path:
        chain.append(reg(prev, s)); prev = s
        tidx = np.where(mouse == s)[0]; y = np.asarray(XY[tidx], float)
        for A_, t_ in reversed(chain): y = (y - t_) @ np.linalg.inv(A_).T
        Xr = np.asarray(X[tidx])[:, gi]
        ur, Gr, cr = grid(y, Xr, lo)
        keep = rng.choice(len(tidx), min(8000, len(tidx)), replace=False)
        out[f'{start}|{s}|real_xy'] = y[keep]; out[f'{start}|{s}|real'] = Xr[keep]
        for k in KEY:
            P = D[k]['steps'][(start, KEY[k], s)]['cells'].astype(np.float32); out[f'{start}|{s}|{k}'] = P
            up, Gp, cp = grid(xy0, P, lo)
            com, ia, ib = np.intersect1d(up, ur, return_indices=True); ok = (cp[ia] >= MINC) & (cr[ib] >= MINC)
            for j, g in enumerate(DG):
                a, b = Gp[ia[ok], j], Gr[ib[ok], j]
                rows.append(dict(start=start, mouse=s, age=AGE[s], held=s in META['heldout_sections'], model=k, gene=g, n_bins=int(ok.sum()),
                                 r=np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan))
Rr = pd.DataFrame(rows); Rr.to_csv(f'{OUT}/c_spatial_r.csv', index=False)
np.savez_compressed(f'{OUT}/c_maps_long.npz', genes=np.array(DG), **{k.replace(' ', '_').replace('|', '__'): v for k, v in out.items()})
pd.set_option('display.width', 250)
W = Rr.pivot_table(index=['start', 'gene'], columns='model', values='r', aggfunc='mean')
W['margin'] = W['DEVO spatial'] - W[['Linear sc', 'DEVO no-spatial']].max(axis=1)
W['wins'] = Rr.pivot_table(index=['start', 'gene', 'mouse'], columns='model', values='r').pipe(lambda d: (d['DEVO spatial'] > d[['Linear sc', 'DEVO no-spatial']].max(axis=1))).groupby(level=[0, 1]).mean()
print(W.round(3).sort_values(['start', 'margin'], ascending=[True, False]).to_string())
print('mean spatial r per model:', Rr.groupby('model').r.mean().round(3).to_dict())
