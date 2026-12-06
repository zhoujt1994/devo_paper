"""Step 8 of methods/6_03_lung_maps_pairing_weight_niche_embedding.md: how well each representation of the microenvironment organises the LUAD outcome
(Figure 6F and Figure S17E).

From the file of step 7 of methods/6_03_*.md. Per patient, representation and gene: kNN R^2 (k = 30, cosine distance, the spot itself excluded) of
(a) the real paired LUAD expression and (b) the real change (LUAD - source): R^2 = 1 - sum (y - mean of y over the 30 neighbours)^2
/ sum (y - mean y)^2. Summary, over all genes and over the differentially expressed genes of the transition: mean R^2 of `learned` and of each other
representation, the number of genes on which `learned` is higher, and a two-sided Wilcoxon signed-rank test over genes.

Command  python score_niche_projection.py $DEVO_PAPER_WORK/lung/intermediate/lung_niche_projection_reps.npz $DEVO_PAPER_WORK/lung/tables/lung
Input    the .npz of step 7 of methods/6_03_*.md
Output   <out>/{n_niche_projection_pergene.csv, n_niche_projection_summary.csv}   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, sys
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.neighbors import NearestNeighbors
z = np.load(sys.argv[1], allow_pickle=True); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
REP = {'learned': z['learned'], 'random init': z['random_init'], 'raw': z['raw'], 'raw PCA-50': z['raw_pca50']}
src, gt, trans, GENES = z['src'], z['gt'], z['trans'], list(z['genes']); DEG = dict(zip(z['deg_transitions'], z['deg']))
def r2(rep, Y):
    _, ind = NearestNeighbors(n_neighbors=31, metric='cosine').fit(rep).kneighbors(rep); loc = Y[ind[:, 1:]].mean(1)
    return 1 - ((Y - loc) ** 2).sum(0) / (((Y - Y.mean(0)) ** 2).sum(0) + 1e-9)
rows, summ = [], []
for t, pt in {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3', 'MIA->LUAD': 'P10'}.items():
    m = trans == t; isdeg = DEG[t]
    for tgt, Y in [('LUAD expression', gt[m]), ('change (LUAD - source)', gt[m] - src[m])]:
        ok = Y.std(0) > 0; S = {k: r2(v[m], Y) for k, v in REP.items()}
        rows += [dict(patient=pt, target=tgt, gene=GENES[g], deg=bool(isdeg[g]), **{k: S[k][g] for k in REP}) for g in np.where(ok)[0]]
        for gs, sel in [('all genes', ok), ('DEGs', ok & isdeg)]:
            for k in ['raw', 'raw PCA-50', 'random init']:
                d = S['learned'][sel] - S[k][sel]
                summ.append(dict(patient=pt, target=tgt, genes=gs, n_genes=int(sel.sum()), comparison=f'learned vs {k}', mean_learned=S['learned'][sel].mean(),
                                 mean_other=S[k][sel].mean(), wins=int((d > 0).sum()), frac_wins=float((d > 0).mean()), p_wilcoxon=wilcoxon(d).pvalue))
        print(pt, tgt, {k: round(float(S[k][ok].mean()), 4) for k in REP}, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/n_niche_projection_pergene.csv', index=False)
pd.DataFrame(summ).to_csv(f'{OUT}/n_niche_projection_summary.csv', index=False)
