"""Step 5 of methods/6_03_lung_maps_pairing_weight_niche_embedding.md: Devo spatial against both fits of Linear sc under two pairings (supporting tables of Figure S17D).

Per differentially expressed gene of step 3 of methods/6_02_*.md, the smoothed-map r (as score5l.py) under the pairing of the figures (alpha 0.5) and under
the expression-only pairing (alpha 0), for Devo spatial, Devo no spatial, Linear sc (pooled; its map equals that of the copy of the
source up to a constant per gene), Linear sc (per cell type) and the copy of the source. Two-sided Wilcoxon signed-rank test and
sign test over the genes.

Input   as score5l.py
Output  $DEVO_PAPER_WORK/lung/tables/alpha_sweep/{score5l_linsc_pergene.csv, score5l_linsc_tests.csv}   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, sys, json, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); warnings.filterwarnings('ignore')
OUT = os.path.join(WORK, 'tables', 'alpha_sweep'); os.makedirs(OUT, exist_ok=True); os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import linsc_lung
R = os.path.join(WORK, 'datasets/lung_moscot_npy'); GENES = json.load(open(f'{R}/meta.json'))['genes']
X = np.load(f'{R}/X.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r'); te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1']}
ld = lambda p: np.load(p, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
m = zs['trans'] == 'AIS->LUAD'; i0 = te['i0'][m]; L = linsc_lung.load()
P = {'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'][m], 'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k'][m],
     'Linear sc (pooled)': L['pooled'][m], 'Linear sc (per cell type)': L['per cell type'][m], 'Copy source': zs['src'][m]}
G0 = pd.read_csv('tables/lung/c_gene_spatial_pcc_P3.csv'); degs = np.array([GENES.index(g) for g in G0.gene])
xy = np.asarray(XY[i0]).astype(float); _, nn = NearestNeighbors(n_neighbors=15).fit(xy).kneighbors(xy); sm = lambda V: V[nn].mean(1)
rowr = lambda A, B: ((A - A.mean(0)) * (B - B.mean(0))).sum(0) / np.sqrt(((A - A.mean(0)) ** 2).sum(0) * ((B - B.mean(0)) ** 2).sum(0) + 1e-12)
SP = {k: sm(v[:, degs]) for k, v in P.items()}; rows, tests = [], []
for a in ['0.5', '0.0']:
    tgt = te['i1'][m] if a == '0.5' else pd.read_parquet(f'{OUT}/pairs_P3_alpha{a}.parquet').set_index('i0').i1.loc[i0].values
    real = sm(np.asarray(X[tgt])[:, degs]); r = {k: rowr(SP[k], real) for k in P}
    rows += [dict(alpha=float(a), gene=g, **{k: r[k][j] for k in P}) for j, g in enumerate(G0.gene)]
    for b in ['Linear sc (pooled)', 'Linear sc (per cell type)', 'DEVO no-spatial']:
        d = r['DEVO spatial'] - r[b]; w = int((d > 0).sum())
        tests.append(dict(pairing=f'alpha {a}', comparison=f'DEVO spatial vs {b}', mean_spatial=r['DEVO spatial'].mean(), mean_other=r[b].mean(),
                          median_diff=np.median(d), wins=w, n=len(d), p_wilcoxon=wilcoxon(d).pvalue, p_sign=binomtest(w, len(d)).pvalue))
pd.DataFrame(rows).to_csv(f'{OUT}/score5l_linsc_pergene.csv', index=False)
T = pd.DataFrame(tests); T.to_csv(f'{OUT}/score5l_linsc_tests.csv', index=False); pd.set_option('display.width', 250); print(T.round(4).to_string(index=False))
