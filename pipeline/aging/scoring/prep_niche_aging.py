"""Steps 4 and 6 of methods/5_04_aging_microenvironment_attribution.md: tables of Figure 5H to J and of Figure S15A, C and D.

Run twice: the first run (step 4) writes d_gene_ig_vs_region.csv, which 155_niche_composition_split.py reads (step 6); the second
run (also step 6) adds ij_composition_split.csv from the output of 155_niche_composition_split.py.
  a_celltype_gain.csv          per cell type, gain of the own microenvironment and q values (from step 3 of methods/5_04_*.md)
  b_pooled_gain.csv            pooled gains and P values (from ig.pkl / ig_perm.pkl)
  d_gene_ig_vs_region.csv      per gene of the microenvironment: share of |IG| of the age score and eta^2 of the brain region on the
                               microenvironment of 40,000 cells of the training mice 53, 1, 61, 11 (seed 0)
  e_celltype_by_gene.csv, e_celltype_top3_genes.csv   signed share of |IG| per cell type x gene; the top 3 genes of each cell type
  k_gene_region_dotplot.csv    mean expression and fraction of expressing cells per region x gene, same 40,000 cells
  ij_composition_split.csv     top 15 genes by attribution and the attribution-weighted mean over all genes (from step 6 of methods/5_04_*.md)
  c_top_niche_genes.csv, f_gain_vs_figure_gap.csv, g_celltype_gain_split.csv, h_celltype_region_gain.csv   (not in source_data/)

Input   $DEVO_PAPER_WORK/aging/results/niche_ig/aging/ (steps 1 to 3 and 6 of methods/5_04_*.md); datasets/aging_h5ct_fwd/{X.npy, nbr_idx48.npy, meta.parquet, meta.json}
Output  $DEVO_PAPER_WORK/aging/tables/supp_niche/   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json, pickle
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
IN = 'results/niche_ig/aging'; OUT = 'tables/supp_niche'; os.makedirs(OUT, exist_ok=True)
D = pickle.load(open(f'{IN}/ig.pkl', 'rb')); PP = pickle.load(open(f'{IN}/ig_perm.pkl', 'rb'))
info = D['info'].astype({c: str for c in D['info'].columns if c != 'cell'}); GENES = D['genes']
IG = D['IG'][:, 0].astype(np.float32)                                   # age-score output
y1, y0, yr = D['y_niche'][:, 0], D['y_base'][:, 0], D['y_real'][:, 0]
yp_ct, yp_rg = PP['y_perm']['celltype'][:, :, 0], PP['y_perm']['niche'][:, :, 0]
e_own = (yr - y1) ** 2; e_ct = ((yr[None] - yp_ct) ** 2).mean(0); e_rg = ((yr[None] - yp_rg) ** 2).mean(0); e_base = (yr - y0) ** 2

# a: per cell type, pooled over both starts (from 154): gain vs another niche of the same type, and of the same type AND region
C1 = pd.read_csv(f'{IN}/celltype/celltype_summary.csv')
pd.DataFrame(dict(celltype=C1.celltype, n_cells=C1.n_cells, gain_type=C1['score gain vs other niche, same type'],
                  q_type=C1['score q vs other niche, same type'], gain_region=C1['score gain vs other niche, same type and region'],
                  q_region=C1['score q vs other niche, same type and region'])).to_csv(f'{OUT}/a_celltype_gain.csv', index=False)
# b: pooled, three references
b = [dict(reference='Other niche, same cell type', gain=1 - e_own.sum() / e_ct.sum(), p=wilcoxon(e_ct, e_own, alternative='greater').pvalue),
     dict(reference='Other niche, same cell type and region', gain=1 - e_own.sum() / e_rg.sum(), p=wilcoxon(e_rg, e_own, alternative='greater').pvalue),
     dict(reference='Typical niche of the cell type', gain=1 - e_own.sum() / e_base.sum(), p=wilcoxon(e_base, e_own, alternative='greater').pvalue)]
pd.DataFrame(b).assign(n_cells=len(info)).to_csv(f'{OUT}/b_pooled_gain.csv', index=False)
# region eta^2 and the region where each niche gene is highest (training sections <= 10 months, as the baseline)
R = os.path.join(WORK, 'datasets/aging_h5ct_fwd')
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx48.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet')
mouse = M.mouse_id.astype(str).values; reg = M.niche.astype(str).str.split(' in ').str[1].values
w = np.where(np.isin(mouse, ['53', '1', '61', '11']))[0]; w = np.sort(np.random.RandomState(0).choice(w, 40000, replace=False))
nb = np.asarray(X[np.asarray(NB[w])]).mean(1); rg = reg[w]; R_ = np.unique(rg)
rmean = np.stack([nb[rg == r].mean(0) for r in R_]); mu = nb.mean(0)
eta2 = sum((rg == r).sum() * (nb[rg == r].mean(0) - mu) ** 2 for r in R_) / (((nb - mu) ** 2).sum(0) + 1e-12)
top_region = R_[rmean.argmax(0)]
m_abs = np.abs(IG).mean(0); m_sgn = IG.mean(0); share = m_abs / m_abs.sum()
# cell type with the highest mean own expression of each gene (same training sections; types with >= 50 cells in the sample), and the runner-up
ctw = M.celltype.astype(str).values[w]; Xw = np.asarray(X[w]); CT = [c for c in np.unique(ctw) if (ctw == c).sum() >= 50]
cmean = np.stack([Xw[ctw == c].mean(0) for c in CT]); rk = np.argsort(-cmean, 0)
top_ct, second_ct = np.array(CT)[rk[0]], np.array(CT)[rk[1]]
G = pd.DataFrame(dict(gene=GENES, mean_abs_IG=m_abs, share_abs_IG=share, mean_signed_IG=m_sgn, region_eta2=eta2, highest_region=top_region,
                      highest_celltype=top_ct, second_celltype=second_ct))
G.to_csv(f'{OUT}/d_gene_ig_vs_region.csv', index=False)
rho = spearmanr(m_abs, eta2); print(f'Spearman(|IG|, eta2) = {rho[0]:.3f}, P = {rho[1]:.2e}')
G.sort_values('share_abs_IG', ascending=False).head(15).to_csv(f'{OUT}/c_top_niche_genes.csv', index=False)
# e: cell type x top genes, signed IG as a share of that cell type's total |IG|
topg = G.sort_values('share_abs_IG', ascending=False).gene.values[:15]; gi = [GENES.index(g) for g in topg]
rows = []
for c, ww in info.groupby('celltype').indices.items():
    tot = np.abs(IG[ww]).mean(0).sum()
    for g, j in zip(topg, gi): rows.append(dict(celltype=c, gene=g, signed_share=IG[ww, j].mean() / tot, abs_share=np.abs(IG[ww, j]).mean() / tot, n=len(ww)))
pd.DataFrame(rows).to_csv(f'{OUT}/e_celltype_by_gene.csv', index=False)
# e (revised): each cell type's own top-3 niche genes by share of its |IG| (all 300 genes), with signed shares of every selected gene
rows = []
for c, ww in info.groupby('celltype').indices.items():
    a_ = np.abs(IG[ww]).mean(0); tot = a_.sum(); s_ = IG[ww].mean(0) / tot; rk_ = np.argsort(-a_)
    for r_, j in enumerate(rk_): rows.append(dict(celltype=c, gene=GENES[j], rank_in_type=r_ + 1, abs_share=a_[j] / tot, signed_share=s_[j], n=len(ww)))
E2 = pd.DataFrame(rows); sel = sorted(set(E2[E2.rank_in_type <= 3].gene))
E2[E2.gene.isin(sel)].to_csv(f'{OUT}/e_celltype_top3_genes.csv', index=False)
# f: link to the figure
L = pd.read_csv(f'{IN}/own_niche_vs_figure_gap.csv')
L = L.rename(columns={'score: error reduction vs other niche': 'gain_vs_other', 'figure gap (spatial - no spatial)': 'figure_gap'})
L[['start', 'celltype']] = L.group.str.split('|', expand=True); L[['group', 'start', 'celltype', 'n', 'gain_vs_other', 'figure_gap']].to_csv(f'{OUT}/f_gain_vs_figure_gap.csv', index=False)
# g: per cell type, the gain vs another cell of the same type split additively on the SSE scale:
#    (SSE_type - SSE_own)/SSE_type = (SSE_type - SSE_region)/SSE_type [region identity] + (SSE_region - SSE_own)/SSE_type [within region]
from statsmodels.stats.multitest import multipletests
rows = []
for c, ww in info.groupby('celltype').indices.items():
    st, sr, so = e_ct[ww].sum(), e_rg[ww].sum(), e_own[ww].sum()
    rows.append(dict(celltype=c, n_cells=len(ww), gain_total=(st - so) / st, part_region=(st - sr) / st, part_within_region=(sr - so) / st))
pd.DataFrame(rows).to_csv(f'{OUT}/g_celltype_gain_split.csv', index=False)
# h: per cell type x region, own-niche gain vs another cell of the same type (any region); one-sided Wilcoxon, BH over all groups
rows = []
for (c, r), ww in info.groupby(['celltype', 'region']).indices.items():
    p = wilcoxon(e_ct[ww], e_own[ww], alternative='greater').pvalue if len(ww) >= 10 else np.nan
    rows.append(dict(celltype=c, region=r, n_cells=len(ww), gain_vs_type=1 - e_own[ww].sum() / e_ct[ww].sum(),
                     gain_vs_type_region=1 - e_own[ww].sum() / e_rg[ww].sum(), p=p))
H = pd.DataFrame(rows); ok = H.p.notna(); H.loc[ok, 'q'] = multipletests(H.p[ok], method='fdr_bh')[1]
H.to_csv(f'{OUT}/h_celltype_region_gain.csv', index=False)
# i, j: composition vs within-type split (155_niche_composition_split.py, which itself reads d_gene_ig_vs_region.csv written above):
#       skipped on the first run (step 4 of methods/5_04_*.md), when that script has not run yet; written by the second run (step 6)
if os.path.exists(f'{IN}/composition/niche_gene_composition_split.csv'):
    S = pd.read_csv(f'{IN}/composition/niche_gene_composition_split.csv')
    wv = S.share_abs_IG / S.share_abs_IG.sum()
    cols = ['r2_composition', 'eta2_niche', 'eta2_composition', 'eta2_within']
    top = S.sort_values('share_abs_IG', ascending=False).head(15)[['gene', 'share_abs_IG'] + cols]
    wrow = pd.DataFrame([dict(gene='Weighted mean (300 genes)', share_abs_IG=1.0, **{c: (wv * S[c]).sum() for c in cols})])
    pd.concat([wrow, top]).to_csv(f'{OUT}/ij_composition_split.csv', index=False)

# k: region behaviour of the panel-e genes: per region, mean own expression and fraction of cells expressing (X > 0), all cells of the
#    same training-section sample; plus the mean niche level (48-neighbour mean, the model input) per region
KG = ['Gfap', 'Thbs4', 'Slc17a7', 'Crym', 'Gad2']; kj = [GENES.index(g) for g in KG]
rows = []
for r_ in R_:
    m_ = rg == r_
    for g, j in zip(KG, kj):
        rows.append(dict(region=r_, gene=g, n_cells=int(m_.sum()), mean_expr=Xw[m_, j].mean(), frac_expr=(Xw[m_, j] > 0).mean(), mean_niche=nb[m_, j].mean()))
pd.DataFrame(rows).to_csv(f'{OUT}/k_gene_region_dotplot.csv', index=False)
print(pd.DataFrame(b).round(4)); print(G.sort_values('share_abs_IG', ascending=False).head(15).round(3).to_string(index=False))
