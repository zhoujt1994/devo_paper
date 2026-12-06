"""Step 2 of methods/5_03_aging_change_accuracy_single_genes.md: the Linear sc baseline of the aging figure, in the format of the rollout dumps of step 3 of methods/5_02_*.md.

Per gene, a least-squares line of expression against age along the training pairs of the ot50 store: shared slope
beta_g = sum(da * dx_g) / sum(da^2); each cell keeps its own intercept, so a start cell is predicted as
x + beta_g * (age_target - age_start). No microenvironment input. Two fits, by evaluation level: one fit over all pairs (pooled) for
the section-level scores and the per-cell maps; one fit per cell type for the scores per group (cell type x region).
The scores use the groups and the age genes of step 2 of methods/5_02_*.md and step 1 of methods/5_03_*.md.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy, meta.json, meta.parquet}, datasets/aging_h5ct_ot50/pairs.parquet (step 5 of methods/5_01_*.md);
        results/aging_rollout_h5ct/{age_gene_ranking.csv, aging_gene_groups.csv, aging_h5ct_latent_sp_ot50/rollout_dump.pkl}
Output  $DEVO_PAPER_WORK/aging/tables/aging/{linsc_rollout_dump.pkl, linsc_group_dpcc.csv}   (read by steps 3 and 4 of methods/5_03_*.md)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json, pickle
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.chdir(WORK)
import numpy as np, pandas as pd

R = os.path.join(WORK, 'datasets/aging_h5ct_fwd'); PO = os.path.join(WORK, 'datasets/aging_h5ct_ot50/pairs.parquet')
IN = 'results/aging_rollout_h5ct'; OUT = 'tables/aging'; os.makedirs(OUT, exist_ok=True)
META = json.load(open(f'{R}/meta.json')); GENES = META['genes']; secs = pd.DataFrame(META['sections']).T; HELD = set(META['heldout_sections'])
AGE = secs.age.astype(float).to_dict()
X = np.load(f'{R}/X.npy').astype(np.float32); M = pd.read_parquet(f'{R}/meta.parquet')
mouse = M.mouse_id.astype(str).values; niche = M.niche.astype(str).values; ctype = M.celltype.astype(str).values
P = pd.read_parquet(PO); P['src'] = P.src.astype(str); P['tgt'] = P.tgt.astype(str); tr = P[P.split == 'train']
assert not (set(tr.src) | set(tr.tgt)) & HELD
da = (tr.tgt.map(AGE) - tr.src.map(AGE)).values.astype(np.float32); i0, i1 = tr.i0.values, tr.i1.values; dX = X[i1] - X[i0]
B_pool = (da[:, None] * dX).sum(0) / (da ** 2).sum(); c0 = ctype[i0]
B_ct = {c: (da[c0 == c, None] * dX[c0 == c]).sum(0) / (da[c0 == c] ** 2).sum() for c in np.unique(c0)}; del dX
print(f'{len(tr):,} training OT pairs, {len(B_ct)} cell types')

DV = pickle.load(open(f'{IN}/aging_h5ct_latent_sp_ot50/rollout_dump.pkl', 'rb')); DG = DV['genes']; gi = [GENES.index(g) for g in DG]
KEY = 'Linear sc rollout'; dump = {'genes': DG, 'steps': {}}
AGEG = pd.read_csv(f'{IN}/age_gene_ranking.csv').gene.values[:50]; ai = np.array([GENES.index(g) for g in AGEG])
A = pd.read_csv(f'{IN}/aging_gene_groups.csv', dtype={'start': str, 'target': str})
GRP = A[A.model == 'DEVO aging_h5ct_latent_sp_ot50'][['start', 'target', 'steps', 'niche']].drop_duplicates()     # the scored groups of 134/136


def pcc(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan


rows = []
for start in sorted({k[0] for k in DV['steps']}):
    idx = np.where(mouse == start)[0]; g_ = niche[idx]; B = np.stack([B_ct.get(c, B_pool) for c in ctype[idx]])
    dump[start] = {'sub_idx': DV[start]['sub_idx'], 'niche': DV[start]['niche']}
    sub = DV[start]['sub_idx']; pos = np.searchsorted(idx, sub); assert np.array_equal(idx[pos], sub)
    for tgt in sorted({k[2] for k in DV['steps'] if k[0] == start}, key=lambda s: AGE[s]):
        dt = AGE[tgt] - AGE[start]; pp = X[idx] + dt * B_pool; pc = X[idx] + dt * B
        dump['steps'][(start, KEY, tgt)] = {'niche_means': {g: pc[g_ == g].mean(0) for g in np.unique(g_)},
                                            'cells': pp[pos][:, gi].astype(np.float32)}
        tsec = np.where(mouse == tgt)[0]; G = GRP[(GRP.start == start) & (GRP.target == tgt)]
        for _, r in G.iterrows():
            mg = g_ == r.niche; s0 = X[idx[mg]].mean(0); real = X[tsec[niche[tsec] == r.niche]].mean(0)
            for fit, pr in (('pooled', pp), ('per cell type', pc)):
                d = pr[mg].mean(0) - s0
                rows.append(dict(start=start, target=tgt, steps=int(r.steps), fit=fit, niche=r.niche, all=pcc(d, real - s0), age=pcc(d[ai], (real - s0)[ai])))
pickle.dump(dump, open(f'{OUT}/linsc_rollout_dump.pkl', 'wb'))
L = pd.DataFrame(rows); L.to_csv(f'{OUT}/linsc_group_dpcc.csv', index=False)
print(L.groupby('fit')[['all', 'age']].mean().round(3).to_string()); print(len(dump['steps']), 'steps ->', OUT)
