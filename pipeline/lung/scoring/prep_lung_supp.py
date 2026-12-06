"""Step 7 of methods/6_01_lung_dataset_pairs_training_prediction.md: checks of the optimal-transport pairs (Figure S16) and supplementary maps.

All pairs of the store (training and held-out patients), per transition (AAH->AIS, AAH->LUAD, AIS->LUAD, MIA->LUAD):
preservation (fraction of pairs with the same source and target cell type, against the expectation under independence), coherence
(mean cosine between paired source and target expression for pairs of the same cell type, against targets shuffled within the type;
at least 100 pairs, 3,000 sampled), Mantel r (600 source spots), composition of the paired targets against the full target section,
reuse (fraction of distinct target spots), the matrix P(target cell type | source cell type), the progression-axis score of source
against paired target, and spot positions with 220 sampled pair links per held-out patient (seed 0).
The second part writes maps of three genes per held-out patient (supp_maps*.{csv,npz}; not in source_data/).

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/; results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/tables/lung/supp_align_{preservation,coherence,mantel,composition,reuse,matrix,progression}.csv,
        supp_align_3d.npz   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, json, itertools, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.spatial.distance import pdist
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

R = os.path.join(WORK, 'datasets/lung_moscot_npy'); OUT = 'tables/lung'
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; CTS = meta['celltypes']; GENES = meta['genes']; NS = len(ORD); K = len(CTS)
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values; pat = M.patient.astype(str).values
ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}
te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']}
i0 = np.concatenate([tr['i0'], te['i0']]); i1 = np.concatenate([tr['i1'], te['i1']])
s0 = np.concatenate([tr['s0'], te['s0']]); s1 = np.concatenate([tr['s1'], te['s1']])
c0, c1 = ct_all[i0], ct_all[i1]
TRS = [(a, b) for a, b in [('AAH', 'AIS'), ('AAH', 'LUAD'), ('AIS', 'LUAD'), ('MIA', 'LUAD')]]
tmask = {f'{a}→{b}': (s0 == ORD.index(a)) & (s1 == ORD.index(b)) for a, b in TRS}
rng = np.random.RandomState(0)
G = lambda idx: np.asarray(X[np.asarray(idx)]).astype(np.float32)
print({k: int(m.sum()) for k, m in tmask.items()}, flush=True)

# ── preservation ──
rows = []
for t, m in tmask.items():
    p0 = np.bincount(c0[m], minlength=K) / m.sum(); p1 = np.bincount(c1[m], minlength=K) / m.sum()
    rows.append(dict(transition=t, n=int(m.sum()), observed=float((c0[m] == c1[m]).mean()), independence=float((p0 * p1).sum())))
pd.DataFrame(rows).to_csv(f'{OUT}/supp_align_preservation.csv', index=False); print(pd.DataFrame(rows).round(3), flush=True)

# ── coherence within cell type ──
def cosr(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9)
rows = []
for c in range(K):
    mm = np.where((c0 == c) & (c1 == c))[0]
    if len(mm) < 100: continue
    sub = rng.choice(mm, min(3000, len(mm)), replace=False); A_ = G(i0[sub]); B_ = G(i1[sub])
    rows.append(dict(celltype=CTS[c], n_pairs=len(mm), ot=float(cosr(A_, B_).mean()), random=float(cosr(A_, B_[rng.permutation(len(sub))]).mean())))
pd.DataFrame(rows).sort_values('n_pairs', ascending=False).to_csv(f'{OUT}/supp_align_coherence.csv', index=False); print(pd.DataFrame(rows).round(3), flush=True)

# ── Mantel ──
rows = []
for t, m in tmask.items():
    ss = rng.choice(np.where(m)[0], 600, replace=False); Ds = pdist(G(i0[ss])); Dt = pdist(G(i1[ss]))
    Dr = pdist(G(i1[ss[rng.permutation(len(ss))]]))
    rows.append(dict(transition=t, ot=float(np.corrcoef(Ds, Dt)[0, 1]), random=float(np.corrcoef(Ds, Dr)[0, 1])))
pd.DataFrame(rows).to_csv(f'{OUT}/supp_align_mantel.csv', index=False); print(pd.DataFrame(rows).round(3), flush=True)

# ── composition and target reuse per patient transition ──
comp, reuse = [], []
for t, m in tmask.items():
    a, b = [ORD.index(x) for x in t.split('→')]
    pats = np.unique(pat[i0[m]])
    pm = np.bincount(c1[m], minlength=K) / m.sum()
    full = (si == b) & np.isin(pat, pats); pt = np.bincount(ct_all[full], minlength=K) / full.sum()
    comp += [dict(transition=t, celltype=CTS[c], true=pt[c], paired=pm[c]) for c in range(K)]
    for p in pats:
        mp = m & (pat[i0] == p)
        reuse.append(dict(transition=t, patient=p, n_pairs=int(mp.sum()), distinct_targets=len(np.unique(i1[mp])) / mp.sum(),
                          heldout=p in meta['test_patients']))
pd.DataFrame(comp).to_csv(f'{OUT}/supp_align_composition.csv', index=False); pd.DataFrame(reuse).to_csv(f'{OUT}/supp_align_reuse.csv', index=False)
C = pd.DataFrame(comp); print('composition r', round(np.corrcoef(C.true, C.paired)[0, 1], 3)); print(pd.DataFrame(reuse).groupby('transition').distinct_targets.describe().round(2), flush=True)

# ── transition matrix ──
Mx = np.zeros((K, K)); np.add.at(Mx, (c0, c1), 1); keep = np.where(Mx.sum(1) >= 50)[0]
row = Mx[keep][:, keep] / Mx[keep].sum(1, keepdims=True)
pd.DataFrame(row, index=[CTS[i] for i in keep], columns=[CTS[i] for i in keep]).to_csv(f'{OUT}/supp_align_matrix.csv')
print('diagonal (all pairs)', round(np.trace(Mx) / Mx.sum(), 3), flush=True)

# ── progression axis (training patients only, as the main analysis) ──
trainp = np.isin(pat, meta['train_patients'])
tsamp = np.sort(np.random.RandomState(0).choice(np.where(trainp)[0], 60000, replace=False)); Xt = G(tsamp); mu = Xt.mean(0)
EP = CTS.index('Epithelial')
axis = (G(np.where(trainp & (ct_all == EP) & (si == ORD.index('LUAD')))[0]).mean(0)
        - G(np.where(trainp & (ct_all == EP) & (si == ORD.index('AAH')))[0]).mean(0)); axis /= np.linalg.norm(axis)
scale = ((Xt - mu) @ axis).std(); score = lambda idx: ((G(idx) - mu) @ axis) / scale
rows, pts = [], {}
for t, m in tmask.items():
    w = np.where(m)[0]; ss = rng.choice(w, min(6000, len(w)), replace=False)
    a_, b_ = score(i0[ss]), score(i1[ss])
    perm = np.concatenate([rng.permutation(np.where(pat[i0[ss]] == p)[0]) for p in np.unique(pat[i0[ss]])])
    idx = np.concatenate([np.where(pat[i0[ss]] == p)[0] for p in np.unique(pat[i0[ss]])])
    br = np.empty_like(b_); br[idx] = b_[perm]
    rows.append(dict(transition=t, n=len(ss), r_ot=float(np.corrcoef(a_, b_)[0, 1]), r_random=float(np.corrcoef(a_, br)[0, 1]),
                     mean_source=float(a_.mean()), mean_target=float(b_.mean())))
    pts[t] = np.c_[a_, b_]
pd.DataFrame(rows).to_csv(f'{OUT}/supp_align_progression.csv', index=False); print(pd.DataFrame(rows).round(3), flush=True)

# ── 3D: held-out patients, both layers + 220 links ──
D3 = {}
for t, p, st in [('AAH→LUAD', 'P1', 'AAH'), ('AIS→LUAD', 'P3', 'AIS'), ('MIA→LUAD', 'P10', 'MIA')]:
    sp = np.where((pat == p) & (si == ORD.index(st)))[0]; tp = np.where((pat == p) & (si == ORD.index('LUAD')))[0]
    mp = np.where(tmask[t] & (pat[i0] == p))[0]; lk = rng.choice(mp, 220, replace=False)
    D3[f'{p}|src_xy'] = np.asarray(XY[sp], float); D3[f'{p}|src_ct'] = ct_all[sp]
    D3[f'{p}|tgt_xy'] = np.asarray(XY[tp], float); D3[f'{p}|tgt_ct'] = ct_all[tp]
    D3[f'{p}|link_src'] = np.asarray(XY[i0[lk]], float); D3[f'{p}|link_tgt'] = np.asarray(XY[i1[lk]], float); D3[f'{p}|link_ct'] = c0[lk]
np.savez_compressed(f'{OUT}/supp_align_3d.npz', celltypes=np.array(CTS), prog_pts=np.array([pts[t] for t in tmask], dtype=object),
                    prog_tr=np.array(list(tmask)), **D3)

# ── maps: same predictions as the main figure ──
ld = lambda q: np.load(q, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
src, gt, trans = zs['src'], zs['gt'], zs['trans']
oh = lambda s: np.eye(NS, dtype=np.float32)[s]
nbm = lambda i: np.asarray(X[np.asarray(NB[i])]).mean(1).astype(np.float32)
P = {'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'], 'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k']}
P['LR'] = Ridge(alpha=10.0).fit(np.hstack([G(tr['i0']), nbm(tr['i0']), oh(tr['s0']), oh(tr['s1'])]),
                                G(tr['i1'])).predict(np.hstack([src, nbm(te['i0']), oh(te['s0']), oh(te['s1'])])).astype(np.float32)
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import linsc_lung
_ls = linsc_lung.load(); P['Linear sc'] = _ls['pooled']                     # maps: pooled fit; cell-type maps use the per-cell-type fit below
P['Linear sc (per cell type)'] = _ls['per cell type']
tsp = np.zeros(len(M), bool); tsp[tr['i0']] = True; tsp[tr['i1']] = True
luad = ORD.index('LUAD'); ref = np.unique(tr['i1'][tr['s1'] == luad])
ref = np.sort(np.random.RandomState(0).choice(ref, min(len(ref), 60000), replace=False))
knn = KNeighborsClassifier(n_neighbors=15, n_jobs=16).fit(G(ref), ct_all[ref])
rowr = lambda A, B: ((A - A.mean(0)) * (B - B.mean(0))).sum(0) / np.sqrt(((A - A.mean(0)) ** 2).sum(0) * ((B - B.mean(0)) ** 2).sum(0) + 1e-12)
MAPS, GR = {}, []
for t, p in [('AAH->LUAD', 'P1'), ('AIS->LUAD', 'P3')]:
    a, b = [ORD.index(x) for x in t.split('->')]; m = trans == t
    A_ = G(np.where(tsp & (si == a))[0]); B_ = G(np.where(tsp & (si == b))[0])
    smd = np.abs(B_.mean(0) - A_.mean(0)) / (np.sqrt(.5 * (A_.var(0) + B_.var(0))) + 1e-8)
    degs = np.where((smd >= 0.25) & (gt[m].std(0) > 0))[0]; degs = degs[np.argsort(-smd[degs])]
    xy = np.asarray(XY[te['i0'][m]], float); _, nn = NearestNeighbors(n_neighbors=15).fit(xy).kneighbors(xy); sm = lambda V: V[nn].mean(1)
    real_s = sm(gt[m][:, degs[:60]]); Cc = np.corrcoef(real_s.T); pick = []
    for j in range(60):                                                   # greedy by |SMD|, real maps pairwise |r| <= 0.30
        if all(abs(Cc[j, q]) <= 0.30 for q in pick): pick.append(j)
        if len(pick) == 3: break
    gi = degs[pick]
    for k in ['DEVO spatial', 'DEVO no-spatial', 'LR', 'Linear sc', 'Copy source']:
        V = (P[k] if k in P else src)[m][:, gi]; rr = rowr(sm(V), sm(gt[m][:, gi]))
        GR += [dict(patient=p, gene=GENES[g], smd=smd[g], model=k, r=float(x)) for g, x in zip(gi, rr)]
    MAPS[f'{p}|xy'] = xy; MAPS[f'{p}|genes'] = np.array([GENES[g] for g in gi])
    MAPS[f'{p}|source'] = sm(src[m][:, gi]); MAPS[f'{p}|real'] = sm(gt[m][:, gi])
    for k in P: MAPS[f'{p}|{k}'] = sm(P[k][m][:, gi])
    MAPS[f'{p}|ct_source'] = te['ct0'][m]; MAPS[f'{p}|ct_real'] = te['ct1'][m]
    for k in P: MAPS[f'{p}|ct_{k}'] = knn.predict(P[k][m])
    print(p, t, 'genes', [GENES[g] for g in gi], 'of', len(degs), 'DEGs', flush=True)
pd.DataFrame(GR).to_csv(f'{OUT}/supp_maps_gene_r.csv', index=False); print(pd.DataFrame(GR).pivot_table(index=['patient', 'gene'], columns='model', values='r').round(3))
np.savez_compressed(f'{OUT}/supp_maps.npz', celltypes=np.array(CTS), **MAPS)
print('->', OUT)
