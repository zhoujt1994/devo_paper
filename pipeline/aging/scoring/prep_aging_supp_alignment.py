"""Step 6 of methods/5_01_aging_atlas_registration_pairs.md: checks of the registration and of the optimal-transport training pairs (Figure S13A).

Uses the training pairs of the ot50 store (13 training transitions) and the registrations. Written: pair links of three
transitions (1->11, 61->70, 75->93; 300 random pairs each and 6,000 background cells per section); per transition, the fraction of
20,000 source cells whose nearest target cell lies in the same brain region, with the registration and with centring only; per
transition, the Mantel r between pairwise expression distances of 600 source cells and of their paired targets, against random
targets of the same cell type; per cell type, the mean cosine between paired source and target expression (at most 3,000 pairs
per transition), against random targets of the same cell type. One random stream, seed 0.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_ot50/{meta.parquet, X.npy, xy.npy, registration.csv, train_pairs.parquet}   (step 5 of methods/5_01_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/aging/{supp_align_links.npz, supp_align_registration.csv, supp_align_mantel.csv,
        supp_align_coherence.csv}   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

D = os.path.join(WORK, 'datasets/aging_h5ct_ot50'); OUT = 'tables/aging'; os.makedirs(OUT, exist_ok=True)
M = pd.read_parquet(f'{D}/meta.parquet'); mouse = M.mouse_id.astype(str).values; ct = M.celltype.astype(str).values
region = M.subregion.astype(str).values
X = np.load(f'{D}/X.npy', mmap_mode='r'); XY = np.load(f'{D}/xy.npy', mmap_mode='r')
REG = pd.read_csv(f'{D}/registration.csv'); REG['src'] = REG.src.astype(str); REG['tgt'] = REG.tgt.astype(str)
reg = lambda s, t: (lambda r: (np.array([[r.A00, r.A01], [r.A10, r.A11]]), np.array([r.t0, r.t1])))(REG[(REG.src == s) & (REG.tgt == t)].iloc[0])
P = pd.read_parquet(f'{D}/train_pairs.parquet'); P['src'] = P.src.astype(str); P['tgt'] = P.tgt.astype(str)
TR = [tuple(x) for x in P[['src', 'tgt']].drop_duplicates().values]
rng = np.random.RandomState(0)
cosr = lambda A, B: ((A - A.mean(1, keepdims=True)) * (B - B.mean(1, keepdims=True))).sum(1) / (
    np.linalg.norm(A - A.mean(1, keepdims=True), axis=1) * np.linalg.norm(B - B.mean(1, keepdims=True), axis=1) + 1e-9)
sec_idx = {s: np.where(mouse == s)[0] for s in np.unique(mouse)}


def rand_same_type(i0, t):
    """for each source cell, a random cell of the same type in target section t"""
    tid = sec_idx[t]; out = np.empty(len(i0), int)
    for c in np.unique(ct[i0]):
        m = ct[i0] == c; pool = tid[ct[tid] == c]; out[m] = rng.choice(pool, m.sum())
    return out


reg_rows, mant_rows, links = [], [], {}
coh = {}
for s, t in TR:
    d = P[(P.src == s) & (P.tgt == t)]; i0, i1 = d.i0.values, d.i1.values
    A_, t_ = reg(s, t)
    # b: registration check
    sid, tid = sec_idx[s], sec_idx[t]; sub = rng.choice(sid, min(20000, len(sid)), replace=False)
    xs, xt = np.asarray(XY[sub], float), np.asarray(XY[tid], float)
    for lab, a in [('registered', xs @ A_.T + t_), ('centred only', xs - xs.mean(0) + xt.mean(0))]:
        _, nn = cKDTree(xt).query(a)
        reg_rows.append(dict(src=s, tgt=t, coords=lab, same_region=float((region[sub] == region[tid[nn]]).mean())))
    # h: Mantel
    ss = rng.choice(len(i0), 600, replace=False)
    j_ot = i1[ss]; j_rd = rand_same_type(i0[ss], t)
    get = lambda idx: np.asarray(X[np.sort(idx)])[np.searchsorted(np.sort(idx), idx)].astype(np.float32)
    Ds = pdist(get(i0[ss])); r_ot = np.corrcoef(Ds, pdist(get(j_ot)))[0, 1]; r_rd = np.corrcoef(Ds, pdist(get(j_rd)))[0, 1]
    mant_rows.append(dict(src=s, tgt=t, mantel_ot=r_ot, mantel_random=r_rd))
    # g: coherence (subsample up to 3000 pairs per cell type per transition; pooled over transitions below)
    for c in np.unique(ct[i0]):
        m = np.where(ct[i0] == c)[0]
        if len(m) < 50: continue
        m = rng.choice(m, min(3000, len(m)), replace=False)
        a0 = get(i0[m]); ot = cosr(a0, get(i1[m])); rd = cosr(a0, get(rand_same_type(i0[m], t)))
        coh.setdefault(c, [[], []]); coh[c][0].append(ot); coh[c][1].append(rd)
    # a: links for three transitions
    if (s, t) in [('1', '11'), ('61', '70'), ('75', '93')]:
        k = f'{s}_{t}'; ls = rng.choice(len(i0), 300, replace=False)
        links[f'{k}__src'] = np.asarray(XY[np.sort(i0[ls])], float)[np.searchsorted(np.sort(i0[ls]), i0[ls])] @ A_.T + t_
        links[f'{k}__tgt'] = np.asarray(XY[np.sort(i1[ls])], float)[np.searchsorted(np.sort(i1[ls]), i1[ls])]
        links[f'{k}__ct'] = ct[i0[ls]]
        bs = np.sort(rng.choice(sid, 6000, replace=False)); bt = np.sort(rng.choice(tid, 6000, replace=False))
        links[f'{k}__bg_src'] = np.asarray(XY[bs], float) @ A_.T + t_; links[f'{k}__bg_src_ct'] = ct[bs]
        links[f'{k}__bg_tgt'] = np.asarray(XY[bt], float); links[f'{k}__bg_tgt_ct'] = ct[bt]
    print(s, t, 'done', flush=True)

Rg = pd.DataFrame(reg_rows); Rg.to_csv(f'{OUT}/supp_align_registration.csv', index=False)
Mt = pd.DataFrame(mant_rows); Mt.to_csv(f'{OUT}/supp_align_mantel.csv', index=False)
Ch = pd.DataFrame([dict(celltype=c, n=int(sum(len(x) for x in v[0])), cos_ot=float(np.concatenate(v[0]).mean()), cos_random=float(np.concatenate(v[1]).mean()))
                   for c, v in coh.items()]).sort_values('n', ascending=False)
Ch.to_csv(f'{OUT}/supp_align_coherence.csv', index=False)
np.savez_compressed(f'{OUT}/supp_align_links.npz', **links)
print(Rg.pivot_table(index=['src', 'tgt'], columns='coords', values='same_region').round(3).to_string())
print(Rg.groupby('coords').same_region.agg(['mean', 'min', 'max']).round(3))
print(Mt.round(3).to_string()); print(Mt[['mantel_ot', 'mantel_random']].mean().round(3))
print(Ch.round(3).to_string())
