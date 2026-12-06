"""Step 3 of methods/5_04_aging_microenvironment_attribution.md: the substitution test and the attributions per cell type (pooled over both starts).

Per cell type: gain of the own microenvironment over that of another cell of the same type, and of the same type and region (age
score: one-sided Wilcoxon signed-rank test over cells; single genes: over the 50 genes; Benjamini-Hochberg over cell types). Top 10
genes of the microenvironment by share of |IG| of the age score, with the eta^2 of the region computed within the cell type (at most
15,000 cells of the training mice 53, 1, 61, 11, regions with at least 30 cells; seed 0) and the region where the gene is highest.

Input   $DEVO_PAPER_WORK/aging/results/niche_ig/aging/{ig.pkl, ig_perm.pkl} (step 1 of methods/5_04_*.md); datasets/aging_h5ct_fwd/{X.npy, nbr_idx48.npy, meta.parquet}
Output  $DEVO_PAPER_WORK/aging/results/niche_ig/aging/celltype/{celltype_summary.csv, celltype_top_niche_genes.csv,
        celltype_output_genes.csv}   (the first two -> source_data/aging/)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, pickle, warnings
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '8'); warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
from statsmodels.stats.multitest import multipletests
IN = 'results/niche_ig/aging'; OUT = f'{IN}/celltype'; os.makedirs(OUT, exist_ok=True)
D = pickle.load(open(f'{IN}/ig.pkl', 'rb')); PP = pickle.load(open(f'{IN}/ig_perm.pkl', 'rb'))
info = D['info'].astype({c: str for c in D['info'].columns if c != 'cell'}); GENES = D['genes']; QN = D['outputs']; IG = D['IG']
Y1, YR = D['y_niche'], D['y_real']; Yc, Yr = PP['y_perm']['celltype'], PP['y_perm']['niche']
e_own = (YR - Y1) ** 2; e_c = ((YR[None] - Yc) ** 2).mean(0); e_r = ((YR[None] - Yr) ** 2).mean(0)       # (N, Q)

R = os.path.join(WORK, 'datasets/aging_h5ct_fwd')
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx48.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet')
mouse = M.mouse_id.astype(str).values; nich = M.niche.astype(str).values
bct = np.array([n.split(' in ')[0] for n in nich]); reg = np.array([n.split(' in ')[1] for n in nich])
young = np.isin(mouse, ['53', '1', '61', '11']); rng = np.random.RandomState(0)

rows, tops, outs = [], [], []
for c, w in info.groupby('celltype').indices.items():
    r = dict(celltype=c, n_cells=len(w), n_regions=info.region.values[w].astype(str).tolist().__len__() and len(set(info.region.values[w])))
    for k, e in [('other niche, same type', e_c), ('other niche, same type and region', e_r)]:
        r[f'score gain vs {k}'] = 1 - e_own[w, 0].sum() / e[w, 0].sum()
        r[f'score P vs {k}'] = wilcoxon(e[w, 0], e_own[w, 0], alternative='greater').pvalue
        g = 1 - e_own[w, 1:].sum(0) / e[w, 1:].sum(0)
        r[f'genes median gain vs {k}'] = np.median(g); r[f'genes P vs {k}'] = wilcoxon(g, alternative='greater').pvalue
    # within-type region eta^2 of each niche gene
    ww = np.where(young & (bct == c))[0]; ww = np.sort(rng.choice(ww, min(len(ww), 15000), replace=False))
    nb = np.asarray(X[np.asarray(NB[ww])]).mean(1); rg = reg[ww]; RR = [x for x in np.unique(rg) if (rg == x).sum() >= 30]
    keep = np.isin(rg, RR); nb, rg = nb[keep], rg[keep]; mu = nb.mean(0)
    eta = sum((rg == x).sum() * (nb[rg == x].mean(0) - mu) ** 2 for x in RR) / (((nb - mu) ** 2).sum(0) + 1e-12)
    hi = np.array(RR)[np.stack([nb[rg == x].mean(0) for x in RR]).argmax(0)]
    A = IG[w, 0].astype(np.float32); ma = np.abs(A).mean(0); ms = A.mean(0); rho = spearmanr(ma, eta)
    r['Spearman(|IG|, within-type region eta2)'] = rho[0]; r['P (Spearman)'] = rho[1]
    r['top-10 IG genes: mean within-type eta2'] = eta[np.argsort(-ma)[:10]].mean(); r['all genes: mean within-type eta2'] = eta.mean()
    r['top-10 share of |IG|'] = np.sort(ma)[::-1][:10].sum() / ma.sum()
    rows.append(r)
    for k, j in enumerate(np.argsort(-ma)[:10]):
        tops.append(dict(celltype=c, rank=k + 1, niche_gene=GENES[j], share=ma[j] / ma.sum(), direction='+' if ms[j] > 0 else '-',
                         within_type_eta2=eta[j], highest_region_for_type=hi[j]))
    # output side
    g = 1 - e_own[w, 1:].sum(0) / e_c[w, 1:].sum(0)
    for q in np.argsort(-g)[:5]:
        Aq = IG[w, 1 + q].astype(np.float32); mq = np.abs(Aq).mean(0); sq = Aq.mean(0); o = np.argsort(-mq)[:5]
        outs.append(dict(celltype=c, age_gene=QN[1 + q], gain_vs_other_niche=g[q],
                         niche_drivers=', '.join(f"{GENES[j]}({'+' if sq[j] > 0 else '-'})" for j in o),
                         self_share=mq[GENES.index(QN[1 + q])] / mq.sum()))
T = pd.DataFrame(rows)
for k in ['score P vs other niche, same type', 'score P vs other niche, same type and region', 'genes P vs other niche, same type',
          'genes P vs other niche, same type and region']:
    T[k.replace('P', 'q', 1)] = multipletests(T[k], method='fdr_bh')[1]
T = T.sort_values('score gain vs other niche, same type', ascending=False)
T.to_csv(f'{OUT}/celltype_summary.csv', index=False); pd.DataFrame(tops).to_csv(f'{OUT}/celltype_top_niche_genes.csv', index=False)
pd.DataFrame(outs).to_csv(f'{OUT}/celltype_output_genes.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
cols = ['celltype', 'n_cells', 'n_regions', 'score gain vs other niche, same type', 'score q vs other niche, same type',
        'score gain vs other niche, same type and region', 'score q vs other niche, same type and region',
        'genes median gain vs other niche, same type', 'genes q vs other niche, same type',
        'Spearman(|IG|, within-type region eta2)', 'top-10 IG genes: mean within-type eta2', 'all genes: mean within-type eta2']
print(T[cols].round(3).to_string(index=False))
TP = pd.DataFrame(tops)
for c in T.celltype:
    t = TP[TP.celltype == c].head(8)
    print(f"{c:18s}", '; '.join(f"{x.niche_gene}{x.direction}[{x.highest_region_for_type},{x.within_type_eta2:.2f}]" for x in t.itertuples()))
print(pd.DataFrame(outs).round(3).to_string(index=False))
