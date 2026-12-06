"""Step 6 of methods/5_04_aging_microenvironment_attribution.md: split of every gene of the microenvironment into neighbour composition and within-type expression.

Same sample as step 4 of methods/5_04_*.md (training mice 53, 1, 61, 11; 40,000 cells, seed 0). niche = mean expression of the 48 neighbours (the model
input); comp = the same neighbours, each replaced by the mean expression of its cell type (means over 200,000 training cells,
seed 1); within = niche - comp. Per gene: the share of the variance of niche that each part carries and the eta^2 of the brain region
on each part, merged with the attribution share of step 4 of methods/5_04_*.md. Also written: the within part by neighbour type and region, the eta^2 of
the region on the own expression of glial types; the median distance to the 48th neighbour is printed.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy, nbr_idx48.npy, xy.npy, meta.parquet}; tables/supp_niche/d_gene_ig_vs_region.csv (step 4 of methods/5_04_*.md)
Output  $DEVO_PAPER_WORK/aging/results/niche_ig/aging/composition/{niche_gene_composition_split.csv (-> source_data/aging/),
        within_part_by_neighbour_type_region.csv, glia_own_expression_region_eta2.csv}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
os.chdir(WORK)
import numpy as np, pandas as pd
R = os.path.join(WORK, 'datasets/aging_h5ct_fwd'); OUT = 'results/niche_ig/aging/composition'; os.makedirs(OUT, exist_ok=True)
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx48.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet')
xy = np.load(f'{R}/xy.npy', mmap_mode='r')
GENES = json.load(open(f'{R}/meta.json'))['genes']; GENES = GENES if isinstance(GENES, list) else eval(GENES)
mouse = M.mouse_id.astype(str).values; reg = M.niche.astype(str).str.split(' in ').str[1].values; ct = M.celltype.astype(str).values
tr = np.where(np.isin(mouse, ['53', '1', '61', '11']))[0]
w = np.sort(np.random.RandomState(0).choice(tr, 40000, replace=False))
idx = np.asarray(NB[w]); flat = idx.ravel()
Xn = np.asarray(X[np.unique(flat)]); pos = np.searchsorted(np.unique(flat), flat)
ctn = ct[flat]
# type means over the training sections (all regions pooled)
T = np.unique(ct[tr]); sub = np.sort(np.random.RandomState(1).choice(tr, 200000, replace=False))
Xs = np.asarray(X[sub]); tmean = {t: Xs[ct[sub] == t].mean(0) for t in T}
nb = Xn[pos].reshape(len(w), 48, -1).mean(1)
comp = np.stack([tmean[t] for t in ctn]).reshape(len(w), 48, -1).mean(1)
within = nb - comp
rg = reg[w]; R_ = np.unique(rg)


def eta2(A):
    mu = A.mean(0); return sum((rg == r).sum() * (A[rg == r].mean(0) - mu) ** 2 for r in R_) / (((A - mu) ** 2).sum(0) + 1e-12)


v_nb, v_c, v_w = nb.var(0), comp.var(0), within.var(0)
r2_comp = 1 - ((nb - comp - (nb - comp).mean(0)) ** 2).mean(0) / (v_nb + 1e-12)        # = 1 - var(within)/var(niche)
G = pd.DataFrame(dict(gene=GENES, var_niche=v_nb, share_var_composition=v_c / (v_c + v_w + 1e-12), r2_composition=r2_comp,
                      eta2_niche=eta2(nb), eta2_composition=eta2(comp), eta2_within=eta2(within)))
ig = pd.read_csv('tables/supp_niche/d_gene_ig_vs_region.csv')[['gene', 'share_abs_IG']]
G = G.merge(ig, on='gene').sort_values('share_abs_IG', ascending=False); G.to_csv(f'{OUT}/niche_gene_composition_split.csv', index=False)
wv = G.share_abs_IG / G.share_abs_IG.sum()
print('IG-weighted over 300 genes: share of niche variance from composition', round((wv * G.share_var_composition).sum(), 3),
      '| r2_composition', round((wv * G.r2_composition).sum(), 3), '| eta2 comp', round((wv * G.eta2_composition).sum(), 3),
      '| eta2 within', round((wv * G.eta2_within).sum(), 3))
print(G.head(15).round(3).to_string(index=False))

# which neighbour types carry the within-type part of the top glial genes, by region
rows = []
dev = Xn[pos] - np.stack([tmean[t] for t in ctn])                                              # (n*48, G)
for g in ['Gfap', 'Thbs4', 'C4b', 'Aqp4', 'Cd44', 'Slc1a2', 'Apod']:
    j = GENES.index(g); d = dev[:, j].reshape(len(w), 48); c = ctn.reshape(len(w), 48)
    for t in ['Astrocyte', 'Oligodendrocyte', 'Microglia', 'Ependymal', 'OPC']:
        contrib = (d * (c == t)).sum(1) / 48
        for r in R_: rows.append(dict(gene=g, neighbour_type=t, region=r, mean_within_contrib=contrib[rg == r].mean()))
P = pd.DataFrame(rows).pivot_table(index=['gene', 'neighbour_type'], columns='region', values='mean_within_contrib')
P.to_csv(f'{OUT}/within_part_by_neighbour_type_region.csv'); print(P.loc[['Gfap', 'Thbs4', 'C4b']].round(3).to_string())

# own-cell regional variation inside glial types (does the panel see regional glial states?)
rows = []
for t in ['Astrocyte', 'Oligodendrocyte', 'Microglia', 'OPC']:
    s = sub[ct[sub] == t]; A = np.asarray(X[s]); r_ = reg[s]; mu = A.mean(0); RR = [r for r in np.unique(r_) if (r_ == r).sum() >= 100]
    e = sum((r_ == r).sum() * (A[r_ == r].mean(0) - mu) ** 2 for r in RR) / (((A - mu) ** 2).sum(0) + 1e-12)
    hi = np.array(RR)[np.stack([A[r_ == r].mean(0) for r in RR]).argmax(0)]
    for j in np.argsort(-e)[:12]: rows.append(dict(celltype=t, n=len(s), gene=GENES[j], own_region_eta2=e[j], highest_region=hi[j]))
O = pd.DataFrame(rows); O.to_csv(f'{OUT}/glia_own_expression_region_eta2.csv', index=False); print(O.round(3).to_string(index=False))

# neighbourhood size
d48 = np.linalg.norm(np.asarray(xy[idx[:, -1]]) - np.asarray(xy[w]), axis=1); dall = np.linalg.norm(np.asarray(xy[idx]) - np.asarray(xy[w])[:, None], axis=2)
print(f'48th-neighbour distance median {np.median(d48):.1f} (IQR {np.percentile(d48, 25):.1f}-{np.percentile(d48, 75):.1f}); max-dist median {np.median(dall.max(1)):.1f}')
print('region cell counts (all sections):', pd.Series(reg).value_counts().to_dict())
