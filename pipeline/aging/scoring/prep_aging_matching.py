"""Step 5 of methods/5_02_aging_training_rollout_pairing_rule.md: comparison of the three pairing rules fwd, ot50 and rand (Figure S13B to D).

Per pairing rule and training transition: the fraction of pairs that stay in the region of the source cell, the median registered
pair distance and the fraction of target cells that are used (locality); per source group (cell type x region, at least 50
cells), the Pearson r over genes between the mean change that the pairs teach (mean paired target - mean source) and the real
change of the section (mean of the group in the target section - mean source), and the ratio of their sizes (fidelity). Pair links of
300 astrocytes of the transition 61->70 are stored for the drawing (seed 0). The benchmark table holds, per rollout and arm, the
mean over groups of the scores of step 4 of methods/5_02_*.md (all genes and the 50 age genes) for the six arms {sp, nosp} x {fwd, ot50, rand}
and for the linear regression. It therefore must run before step 1 of methods/5_03_*.md, which writes aging_gene_groups.csv again for two arms.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_{fwd,ot50,rand}/train_pairs.parquet, aging_h5ct_fwd/{X.npy, xy.npy, meta.parquet,
        registration.csv} (step 5 of methods/5_01_*.md); results/aging_rollout_h5ct/aging_gene_groups.csv with six arms (step 4 of methods/5_02_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/aging/{supp_matching_locality.csv, supp_matching_fidelity.csv, supp_matching_links.npz,
        supp_matching_benchmark.csv}   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

D = os.path.join(WORK, 'datasets'); OUT = 'tables/aging'; os.makedirs(OUT, exist_ok=True)
KINDS = ['fwd', 'ot50', 'rand']
M = pd.read_parquet(f'{D}/aging_h5ct_fwd/meta.parquet'); mouse = M.mouse_id.astype(str).values; niche = M.niche.astype(str).values; ct = M.celltype.astype(str).values
X = np.load(f'{D}/aging_h5ct_fwd/X.npy', mmap_mode='r'); XY = np.load(f'{D}/aging_h5ct_fwd/xy.npy', mmap_mode='r')
REG = pd.read_csv(f'{D}/aging_h5ct_fwd/registration.csv'); REG['src'] = REG.src.astype(str); REG['tgt'] = REG.tgt.astype(str)
def reg(s, t):
    r = REG[(REG.src == s) & (REG.tgt == t)].iloc[0]; return np.array([[r.A00, r.A01], [r.A10, r.A11]]), np.array([r.t0, r.t1])
grp_means = {}
def gmean(s):
    if s not in grp_means:
        idx = np.where(mouse == s)[0]; Xs = np.asarray(X[idx]); nn = niche[idx]
        grp_means[s] = {g: Xs[nn == g].mean(0) for g in np.unique(nn) if (nn == g).sum() >= 50}
    return grp_means[s]

loc, fid, links = [], [], {}
rng = np.random.RandomState(0)
for k in KINDS:
    P = pd.read_parquet(f'{D}/aging_h5ct_{k}/train_pairs.parquet'); P['src'] = P.src.astype(str); P['tgt'] = P.tgt.astype(str)
    for (s, t), d in P.groupby(['src', 't' + 'gt']):
        A_, t_ = reg(s, t); i0, i1 = d.i0.values, d.i1.values
        dist = np.linalg.norm(np.asarray(XY[i0], float) @ A_.T + t_ - np.asarray(XY[i1], float), axis=1)
        loc.append(dict(pairing=k, src=s, tgt=t, same_region=float((niche[i0] == niche[i1]).mean()), median_dist_um=float(np.median(dist)),
                        targets_used=len(np.unique(i1)) / int((mouse == t).sum())))
        X0, X1 = np.asarray(X[i0]), np.asarray(X[i1]); g0 = niche[i0]; real_t = gmean(t)
        for g in np.unique(g0):
            m = g0 == g
            if m.sum() < 50 or g not in real_t: continue
            src_mean = X0[m].mean(0); dp = X1[m].mean(0) - src_mean; dr = real_t[g] - src_mean
            fid.append(dict(pairing=k, src=s, tgt=t, niche=g, n=int(m.sum()), r=float(np.corrcoef(dp, dr)[0, 1]), size_ratio=float(np.linalg.norm(dp) / np.linalg.norm(dr))))
        if (s, t) == ('61', '70'):
            sel = np.where(ct[i0] == 'Astrocyte')[0]; sel = rng.choice(sel, 300, replace=False) if k == KINDS[0] else links['sel_ids']
            if k == KINDS[0]: links['sel_ids'] = sel; sel_i0 = i0[sel]
            pos = pd.Series(np.arange(len(i0)), index=i0); j = pos.reindex(links.get('i0', i0[sel])).values; links.setdefault('i0', i0[sel])
            links[f'{k}_src'] = np.asarray(XY[i0[j]], float) @ A_.T + t_; links[f'{k}_tgt'] = np.asarray(XY[i1[j]], float)
            links['bg'] = np.asarray(XY[np.where(mouse == t)[0][::6]], float); links['bg_ast'] = np.asarray(XY[np.where((mouse == t) & (ct == 'Astrocyte'))[0]], float)
    print(k, 'done', flush=True)
L = pd.DataFrame(loc); F = pd.DataFrame(fid)
L.to_csv(f'{OUT}/supp_matching_locality.csv', index=False); F.to_csv(f'{OUT}/supp_matching_fidelity.csv', index=False)
np.savez_compressed(f'{OUT}/supp_matching_links.npz', **{k: v for k, v in links.items() if k not in ('sel_ids',)})
print(L.groupby('pairing')[['same_region', 'median_dist_um', 'targets_used']].mean().round(3))
print(F.groupby('pairing')[['r', 'size_ratio']].median().round(3))

# downstream: section Δ-PCC per rollout (136), spatial and no-spatial model per pairing
A = pd.read_csv('results/aging_rollout_h5ct/aging_gene_groups.csv', dtype={'start': str, 'target': str})
A = A[A.model.str.startswith('DEVO aging_h5ct_latent_') | (A.model == 'LR rollout')]
A['arm'] = A.model.str.replace('DEVO aging_h5ct_latent_', '').replace({'LR rollout': 'lr'})
B = A.groupby(['start', 'target', 'arm'])[['sec|all genes', 'sec|global top-50']].mean().reset_index().rename(columns={'sec|all genes': 'all', 'sec|global top-50': 'age'})
B.to_csv(f'{OUT}/supp_matching_benchmark.csv', index=False)
W = B.pivot_table(index=['start', 'target'], columns='arm', values='age')
print(W.mean().round(3).to_dict())
for k in KINDS:
    d = W[f'sp_{k}'] - W[f'nosp_{k}']; print(f'{k}: spatial - no spatial {d.mean():+.3f}, {(d > 0).sum()}/{len(d)}, P = {wilcoxon(d).pvalue:.2g}')
for k in ['fwd', 'rand']:
    d = W['sp_ot50'] - W[f'sp_{k}']; print(f'sp_ot50 - sp_{k}: {d.mean():+.3f}, {(d > 0).sum()}/{len(d)}, P = {wilcoxon(d).pvalue:.2g}')
