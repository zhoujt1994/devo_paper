"""Step 5 of methods/6_03_lung_maps_pairing_weight_niche_embedding.md: map correlation of P3 under each pairing of the alpha sweep (Figure S17D).

The predictions depend only on the source spot, so they stay fixed; only the real map changes with the pairing. For alpha = 0.5
(the pairing of the figures), 0.25, 0.9 and 0 (expression only): per differentially expressed gene of step 3 of methods/6_02_*.md, the Pearson r
between the smoothed predicted and real maps (mean over the 15 nearest spots), for Devo spatial, Devo no spatial, the ridge
regression, Linear sc (pooled) and the copy of the source. Also written: a rotation null for the pairing of the figures (the section
is rotated by a random angle about its centre, 200 draws, seed 0, and every spot receives the prediction of the nearest rotated spot).

Input   $DEVO_PAPER_WORK/lung/tables/alpha_sweep/pairs_P3_alpha*.parquet (step 4 of methods/6_03_*.md); tables/lung/c_gene_spatial_pcc_P3.csv (step 3 of methods/6_02_*.md);
        datasets/lung_moscot_npy/; results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/tables/alpha_sweep/{score5l_pairing.csv, score5l_pairing_summary.csv, score5l_rotation_null.csv}
        (the first two -> source_data/lung/)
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
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import linsc_lung
R = os.path.join(WORK, 'datasets/lung_moscot_npy'); meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; GENES = meta['genes']; NS = len(ORD)
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r')
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}; te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}
ld = lambda p: np.load(p, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
src, gt, trans = zs['src'], zs['gt'], zs['trans']; m = trans == 'AIS->LUAD'; i0 = te['i0'][m]
assert np.allclose(gt[m], np.asarray(X[te['i1'][m]]), atol=1e-4)
oh = lambda s: np.eye(NS, dtype=np.float32)[s]; nbm = lambda i: np.asarray(X[np.asarray(NB[i])]).mean(1).astype(np.float32)
lr = Ridge(alpha=10.0).fit(np.hstack([np.asarray(X[tr['i0']]), nbm(tr['i0']), oh(tr['s0']), oh(tr['s1'])]), np.asarray(X[tr['i1']])) \
    .predict(np.hstack([src[m], nbm(i0), oh(te['s0'][m]), oh(te['s1'][m])])).astype(np.float32)
P = {'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'][m], 'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k'][m],
     'LR': lr, 'Linear sc': linsc_lung.load()['pooled'][m], 'Copy source': src[m]}
G0 = pd.read_csv('tables/lung/c_gene_spatial_pcc_P3.csv'); degs = np.array([GENES.index(g) for g in G0.gene])
xy = np.asarray(XY[i0]).astype(float); _, nn = NearestNeighbors(n_neighbors=15).fit(xy).kneighbors(xy); sm = lambda V: V[nn].mean(1)
rowr = lambda A, B: ((A - A.mean(0)) * (B - B.mean(0))).sum(0) / np.sqrt(((A - A.mean(0)) ** 2).sum(0) * ((B - B.mean(0)) ** 2).sum(0) + 1e-12)
SP = {k: sm(v[:, degs]) for k, v in P.items()}
rows = []
for a in ['0.5', '0.25', '0.9', '0.0']:
    pr = pd.read_parquet(f'{OUT}/pairs_P3_alpha{a}.parquet').set_index('i0').i1; tgt = pr.loc[i0].values
    real = sm(np.asarray(X[tgt])[:, degs])
    if a == '0.5': print('alpha 0.5 targets identical to the figure pairing:', (tgt == te['i1'][m]).mean().round(4))
    for k in P: rows += [dict(alpha=float(a), model=k, gene=g, r=v) for g, v in zip(G0.gene, rowr(SP[k], real))]
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/score5l_pairing.csv', index=False)
W = D.pivot_table(index=['alpha', 'gene'], columns='model', values='r')
pd.set_option('display.width', 250)
print('\nTrio, smoothed r by pairing:'); print(W.loc[(slice(None), ['HORMAD1', 'SMOC2', 'KRT15']), :].round(2).to_string())
S = []
for a, w in W.groupby(level=0):
    d = dict(alpha=a, n_degs=len(w)); d.update({f'mean r {k}': w[k].mean() for k in P})
    for b in ['Copy source', 'DEVO no-spatial', 'LR']: d[f'spatial > {b}'] = (w['DEVO spatial'] > w[b]).mean()
    d['spatial best'] = (w.idxmax(1) == 'DEVO spatial').mean(); S.append(d)
S = pd.DataFrame(S); S.to_csv(f'{OUT}/score5l_pairing_summary.csv', index=False); print('\nAll DEGs:'); print(S.round(3).T.to_string())
# rotation null for the original pairing
real = sm(gt[m][:, degs]); c = xy.mean(0); rng = np.random.RandomState(0); trio = [list(G0.gene).index(g) for g in ['HORMAD1', 'SMOC2', 'KRT15']]
tree = NearestNeighbors(n_neighbors=1).fit(xy); nul = []
for b in range(200):
    th = rng.uniform(0.25, 2 * np.pi - 0.25); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    j = tree.kneighbors((xy - c) @ Rm.T + c)[1][:, 0]
    for k in ['DEVO spatial', 'Copy source']:
        r_ = rowr(sm(P[k][:, degs][j]), real); nul += [dict(draw=b, model=k, gene=G0.gene[t], r=r_[t]) for t in trio] + [dict(draw=b, model=k, gene='mean all DEGs', r=r_.mean())]
N = pd.DataFrame(nul); N.to_csv(f'{OUT}/score5l_rotation_null.csv', index=False)
obs = W.loc[0.5]
print('\nRotation null (200 draws), original pairing:')
for k in ['DEVO spatial', 'Copy source']:
    for g in ['HORMAD1', 'SMOC2', 'KRT15', 'mean all DEGs']:
        o = obs[k].mean() if g == 'mean all DEGs' else obs.loc[g, k]; n = N[(N.model == k) & (N.gene == g)].r
        print(f'  {k:12s} {g:14s} observed {o:.2f}  null mean {n.mean():.2f}  95th {n.quantile(.95):.2f}  P = {(1 + (n >= o).sum()) / (1 + len(n)):.3f}')
