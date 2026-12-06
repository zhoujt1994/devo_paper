"""Step 6 of methods/6_02_lung_change_accuracy_composition_states.md: states of AT2 spots from the precursor lesion to LUAD (Figure S17A).

State space = 30 principal components of at most 60,000 LUAD spots of the training patients (seed 0; genes standardised with their
mean and SD). For P1 and P3, five sets of the AT2 source spots are projected: source, real paired LUAD target, Devo spatial,
Devo no spatial and Linear sc (fit per cell type). Distance to the real target states = energy distance in the 30 components
(2,000-spot subsamples, mean and SD over seeds 0 to 4). A joint UMAP of 2,500 AT2 source spots per patient (seed 0) is stored
for the drawing.

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/; results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/tables/lung/{m_state_energy.csv, m_state_umap.npz}   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, json, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd, umap
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
R = os.path.join(WORK, 'datasets/lung_moscot_npy'); OUT = 'tables/lung'
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; CTS = meta['celltypes']
X = np.load(f'{R}/X.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet'); ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}
te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']}
ld = lambda p: np.load(p, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
src, gt, trans = zs['src'], zs['gt'], zs['trans']
du = (tr['s1'] - tr['s0']).astype(np.float32); dX = np.asarray(X[tr['i1']]) - np.asarray(X[tr['i0']]); c0 = ct_all[tr['i0']]
dt = (te['s1'] - te['s0']).astype(np.float32)[:, None]; lin = src + dt * ((du[:, None] * dX).sum(0) / (du ** 2).sum())
for c in np.unique(te['ct0']):
    k = c0 == c
    if k.sum() >= 50: j = te['ct0'] == c; lin[j] = src[j] + dt[j] * ((du[k, None] * dX[k]).sum(0) / (du[k] ** 2).sum())
del dX
SETS = {'Source': src, 'Real LUAD': gt, 'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'],
        'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k'], 'Linear sc': lin}
luad = ORD.index('LUAD'); ref = np.unique(tr['i1'][tr['s1'] == luad]); ref = np.sort(np.random.RandomState(0).choice(ref, min(len(ref), 60000), replace=False))
Xr = np.asarray(X[ref]).astype(np.float32); mu = Xr.mean(0); sd = Xr.std(0) + 1e-6
pca = PCA(30, random_state=0).fit((Xr - mu) / sd); tf = lambda A: pca.transform((np.asarray(A, np.float32) - mu) / sd)

def energy(A, B, n=2000, seeds=5):
    out = []
    for s in range(seeds):
        r = np.random.RandomState(s); a = A[r.choice(len(A), min(n, len(A)), replace=False)]; b = B[r.choice(len(B), min(n, len(B)), replace=False)]
        out.append(2 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean())
    return float(np.mean(out)), float(np.std(out))

rows, emb = [], {}
for t, pt in {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3'}.items():
    m = trans == t; k = te['ct0'][m] == CTS.index('AT2'); Z = {s: tf(v[m][k]) for s, v in SETS.items()}
    for s in SETS:
        if s != 'Real LUAD': e, esd = energy(Z[s], Z['Real LUAD']); rows.append(dict(patient=pt, transition=t, set=s, n_at2_spots=int(k.sum()), energy=e, energy_sd_seeds=esd))
    idx = np.sort(np.random.RandomState(0).choice(k.sum(), min(2500, k.sum()), replace=False))
    U = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(np.vstack([Z[s][idx] for s in SETS]))
    for i, s in enumerate(SETS): emb[f'{pt}|{s}'] = U[i * len(idx):(i + 1) * len(idx)]
E = pd.DataFrame(rows); E.to_csv(f'{OUT}/m_state_energy.csv', index=False); print(E.round(3).to_string(index=False))
np.savez_compressed(f'{OUT}/m_state_umap.npz', **emb)
