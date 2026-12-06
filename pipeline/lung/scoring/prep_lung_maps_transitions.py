"""Step 2 of methods/6_03_lung_maps_pairing_weight_niche_embedding.md: map correlation per differentially expressed gene for P1 and P3 (Figure S17B and C).

Per gene of the transition (|standardised mean difference| >= 0.25 between the two stages on training spots, as step 3 of methods/6_02_*.md): Pearson r
between the smoothed predicted and the smoothed real LUAD map (mean over the 15 nearest source spots; the test pairs of the store),
for Devo spatial, Devo no spatial and Linear sc (pooled fit).

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/; results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/tables/supp_general/lung_maps_transitions_pergene.csv   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, sys, json, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import linsc_lung
R = os.path.join(WORK, 'datasets/lung_moscot_npy'); meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; GENES = meta['genes']
X = np.load(f'{R}/X.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1']}; te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1']}
tsp = np.zeros(len(M), bool); tsp[tr['i0']] = True; tsp[tr['i1']] = True
ld = lambda p: np.load(p, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
gt, trans = zs['gt'], zs['trans']; L = linsc_lung.load()
PALL = {'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'], 'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k'], 'Linear sc': L['pooled']}
rowr = lambda A, B: ((A - A.mean(0)) * (B - B.mean(0))).sum(0) / np.sqrt(((A - A.mean(0)) ** 2).sum(0) * ((B - B.mean(0)) ** 2).sum(0) + 1e-12)
rows = []
for t, pt in {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3'}.items():
    a, b = [ORD.index(x) for x in t.split('->')]; m = trans == t
    A_ = np.asarray(X[tsp & (si == a)]); B_ = np.asarray(X[tsp & (si == b)])
    smd = np.abs(B_.mean(0) - A_.mean(0)) / (np.sqrt(.5 * (A_.var(0) + B_.var(0))) + 1e-8); degs = np.where((smd >= 0.25) & (gt[m].std(0) > 0))[0]
    xy = np.asarray(XY[te['i0'][m]]).astype(float); _, nn = NearestNeighbors(n_neighbors=15).fit(xy).kneighbors(xy); sm = lambda V: V[nn].mean(1)
    real = sm(np.asarray(X[te['i1'][m]])[:, degs]); r = {k: rowr(sm(v[m][:, degs]), real) for k, v in PALL.items()}
    rows += [dict(transition=t, patient=pt, gene=GENES[g], smd=smd[g], **{k: r[k][j] for k in PALL}) for j, g in enumerate(degs)]
    print(t, pt, len(degs), 'DEGs', {k: round(float(v.mean()), 3) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv('tables/supp_general/lung_maps_transitions_pergene.csv', index=False)
