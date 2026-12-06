"""Step 3 of methods/6_02_lung_change_accuracy_composition_states.md: tables of Figure 6B, C and E.

Held-out patients P1 (AAH->LUAD) and P3 (AIS->LUAD). Models: Devo spatial and Devo no spatial (checkpoints at 10,000 steps, target
label withheld), Linear sc (linsc_lung.py), the ridge regression and the copy of the source.
  a_population_dpcc.csv, b_celltype_dpcc.csv   the scores of step 1 of methods/6_02_*.md, plus Linear sc scored with the same code (pooled fit for the
                                               population score, fit per cell type for the score per source cell type)
  b_celltype_tests.csv                         two-sided Wilcoxon signed-rank tests over the (transition, cell type) groups
  c_gene_spatial_pcc_P3.csv                    per differentially expressed gene of AIS->LUAD: Pearson r between the predicted and the
                                               real map of P3, raw and after a mean over the 15 nearest spots
  c_maps_P3.npz                                smoothed maps of the three genes of Figure 6E (HORMAD1, SMOC2, KRT15). The three genes
                                               are fixed in the script; the script asserts that each passes the rule (Devo spatial
                                               better than Linear sc, copy source and Devo no spatial by at least 0.02 in smoothed r,
                                               and r of at least 0.55) and prints the trio that the rule would pick on its own.
  e_celltype_f1.csv, d_umap_generated_P1.csv, f_confusion.csv   (not in source_data/)

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/; results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md);
        results/lung_protocol_benchmark/dyn10k/{pop_dpcc.csv, ct_dpcc.csv, celltype_knn_f1.csv} (steps 1 and 2 of methods/6_02_*.md)
Output  $DEVO_PAPER_WORK/lung/tables/lung/   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, json, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier

R = os.path.join(WORK, 'datasets/lung_moscot_npy'); B = 'results/lung_protocol_benchmark/dyn10k'
OUT = 'tables/lung'; os.makedirs(OUT, exist_ok=True)
MIN = 200
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; CTS = meta['celltypes']; GENES = meta['genes']; NS = len(ORD)
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values; ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}
te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']}
tsp = np.zeros(len(M), bool); tsp[tr['i0']] = True; tsp[tr['i1']] = True
PAT = {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3', 'MIA->LUAD': 'P10'}
ld = lambda p: np.load(p, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
src, gt, trans = zs['src'], zs['gt'], zs['trans']; assert np.array_equal(zn['gt'], gt)
oh = lambda s: np.eye(NS, dtype=np.float32)[s]
nbm = lambda i: np.asarray(X[np.asarray(NB[i])]).mean(1).astype(np.float32)
P = {'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'], 'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k']}
P['LR'] = Ridge(alpha=10.0).fit(np.hstack([np.asarray(X[tr['i0']]), nbm(tr['i0']), oh(tr['s0']), oh(tr['s1'])]),
                                np.asarray(X[tr['i1']])).predict(np.hstack([src, nbm(te['i0']), oh(te['s0']), oh(te['s1'])])).astype(np.float32)
P['Copy source'] = src
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import linsc_lung
LS = linsc_lung.load(); P['Linear sc'] = LS['pooled']          # Linear sc, as in Figs. 2 and 3 (linsc_lung.py): pooled fit for maps and
                                                                    # population scores, per-cell-type fit for per-source-type scores
REN = {'Dyn 10k spatial': 'DEVO spatial', 'Dyn 10k no-spatial': 'DEVO no-spatial', 'LR': 'LR', 'Copy source': 'Copy source',
       'GT expression (ceiling)': 'Real target expression'}
pcc = lambda u, v: float(np.corrcoef(u, v)[0, 1])

# ── a, b: benchmarks (protocol benchmark tables) ───────────────────────────
pop = pd.read_csv(f'{B}/pop_dpcc.csv'); pop = pop[pop.model.isin(REN)].assign(model=lambda d: d.model.map(REN))
ct = pd.read_csv(f'{B}/ct_dpcc.csv'); ct = ct[ct.model.isin(REN)].assign(model=lambda d: d.model.map(REN))
# Linear sc rows, scored with the code of step 1 of methods/6_02_*.md (DEGs |SMD| >= 0.25 on training spots; >= MIN source spots, >= 5 DEGs)
def _deg(a, b, cmask=None):
    ma = tsp & (si == a); mb = tsp & (si == b)
    if cmask is not None: ma = ma & cmask; mb = mb & cmask
    if ma.sum() < 50 or mb.sum() < 50: return np.array([], int)
    A_ = np.asarray(X[ma]); B_ = np.asarray(X[mb]); return np.where(np.abs(B_.mean(0) - A_.mean(0)) / (np.sqrt(.5 * (A_.var(0) + B_.var(0))) + 1e-8) >= 0.25)[0]
_pcc = lambda u, v: float(np.corrcoef(u, v)[0, 1])
lp, lc = [], []
for t_, pt_ in [(t, p) for t, p in PAT.items() if p in set(pop.patient)]:          # the patients of the 130 table (P1, P3)
    a_, b_ = [ORD.index(x) for x in t_.split('->')]; m_ = trans == t_; dg_ = gt[m_] - src[m_]; g_ = _deg(a_, b_)
    chk = _pcc(dg_[:, g_].mean(0), (P['DEVO spatial'][m_] - src[m_])[:, g_].mean(0))       # reproduces the 130 table
    assert abs(chk - pop[(pop.model == 'DEVO spatial') & (pop.patient == pt_)].pcc.iloc[0]) < 1e-3, (pt_, chk)
    lp.append(dict(model='Linear sc', patient=pt_, pcc=_pcc(dg_[:, g_].mean(0), (LS['pooled'][m_] - src[m_])[:, g_].mean(0))))
    for ci_, c_ in enumerate(CTS):
        mc_ = te['ct0'][m_] == ci_
        if mc_.sum() < MIN: continue
        gc_ = _deg(a_, b_, ct_all == ci_)
        if len(gc_) < 5: continue
        lc.append(dict(model='Linear sc', transition=t_, celltype=c_, n_spots=int(mc_.sum()),
                       pcc=_pcc(dg_[mc_][:, gc_].mean(0), (LS['per cell type'][m_] - src[m_])[mc_][:, gc_].mean(0))))
pop = pd.concat([pop, pd.DataFrame(lp)], ignore_index=True); pop.to_csv(f'{OUT}/a_population_dpcc.csv', index=False)
lc = pd.DataFrame(lc).merge(ct[ct.model == 'DEVO spatial'][['transition', 'celltype']], on=['transition', 'celltype'])   # the figure's groups
ct = pd.concat([ct, lc], ignore_index=True); ct.to_csv(f'{OUT}/b_celltype_dpcc.csv', index=False)
piv = ct.pivot_table(index=['transition', 'celltype'], columns='model', values='pcc')
st = []
for a_, b_ in [('DEVO spatial', 'Linear sc'), ('DEVO spatial', 'DEVO no-spatial'), ('DEVO no-spatial', 'Linear sc'), ('DEVO spatial', 'LR'), ('DEVO no-spatial', 'LR')]:
    d = (piv[a_] - piv[b_]).dropna(); st.append(dict(a=a_, b=b_, n=len(d), mean_diff=d.mean(), wins=int((d > 0).sum()), p_wilcoxon=wilcoxon(d).pvalue))
pd.DataFrame(st).to_csv(f'{OUT}/b_celltype_tests.csv', index=False); print(pd.DataFrame(st).round(4).to_string())
f1 = pd.read_csv(f'{B}/celltype_knn_f1.csv'); f1 = f1[f1.model.isin(REN) & f1.patient.isin(['P1', 'P3'])].assign(model=lambda d: d.model.map(REN)); f1.to_csv(f'{OUT}/e_celltype_f1.csv', index=False)
print(pop.pivot(index='model', columns='patient', values='pcc').round(3), f1.pivot(index='model', columns='patient', values='macro_f1').round(3), sep='\n')

# ── c: three DEVO-best genes with different spatial patterns, P3 (AIS -> LUAD), among the transition's DEGs (|SMD| >= 0.25 on
# training spots). Maps are 15-nearest-spot means (same smoothing for every column). Rule: DEVO spatial beats Linear sc, copy source and
# no spatial by >= 0.02 smoothed r (and reaches >= 0.55); among those, the trio whose real smoothed maps correlate <= 0.30 pairwise
# with the largest mean margin over the best other model ──
import itertools
from sklearn.neighbors import NearestNeighbors
t = 'AIS->LUAD'; a, b = [ORD.index(x) for x in t.split('->')]; m = trans == t
A_ = np.asarray(X[tsp & (si == a)]); B_ = np.asarray(X[tsp & (si == b)])
smd = np.abs(B_.mean(0) - A_.mean(0)) / (np.sqrt(.5 * (A_.var(0) + B_.var(0))) + 1e-8); degs = np.where((smd >= 0.25) & (gt[m].std(0) > 0))[0]
xy = np.asarray(XY[te['i0'][m]]); _, nn = NearestNeighbors(n_neighbors=15).fit(xy).kneighbors(xy); sm = lambda V: V[nn].mean(1)
rowr = lambda A, B: ((A - A.mean(0)) * (B - B.mean(0))).sum(0) / np.sqrt(((A - A.mean(0)) ** 2).sum(0) * ((B - B.mean(0)) ** 2).sum(0) + 1e-12)
G = pd.DataFrame(dict(gene=[GENES[g] for g in degs], smd=smd[degs]))
for k in P:
    G[f'raw|{k}'] = rowr(P[k][m][:, degs], gt[m][:, degs]); G[f'smooth|{k}'] = rowr(sm(P[k][m][:, degs]), sm(gt[m][:, degs]))
OTH = ['smooth|Linear sc', 'smooth|Copy source', 'smooth|DEVO no-spatial']
G['margin'] = G['smooth|DEVO spatial'] - G[OTH].max(1); G = G.sort_values('margin', ascending=False); G.to_csv(f'{OUT}/c_gene_spatial_pcc_P3.csv', index=False)
cand = G[(G.margin >= 0.02) & (G['smooth|DEVO spatial'] >= 0.55)].reset_index(drop=True)
C = np.corrcoef(sm(gt[m][:, [GENES.index(g) for g in cand.gene]]).T)
trios = [t_ for t_ in itertools.combinations(range(len(cand)), 3) if max(abs(C[i, j]) for i, j in itertools.combinations(t_, 2)) <= 0.30]
top = cand.gene.values[list(max(trios, key=lambda t_: cand.margin.values[list(t_)].mean()))]
print('trio picked by the rule with Linear sc as baseline:', list(top))
KEEP = ['HORMAD1', 'SMOC2', 'KRT15']                       # the three genes of Figure 6E; the assertion checks that all three
assert set(KEEP) <= set(cand.gene); top = np.array(KEEP)    # pass the rule above (DEVO spatial best by >= 0.02, r >= 0.55)
gi = [GENES.index(g) for g in top]
print(f'{len(G)} DEGs; DEVO spatial best (smoothed) on {len(cand)}; chosen {list(top)}')
print(f"smoothed r, DEVO spatial > LR on {(G['smooth|DEVO spatial'] > G['smooth|LR']).mean():.2f} of DEGs; raw r on {(G['raw|DEVO spatial'] > G['raw|LR']).mean():.2f}")
print(G.set_index('gene').loc[top].round(3).to_string())
np.savez_compressed(f'{OUT}/c_maps_P3.npz', genes=top, xy=xy, source=sm(src[m][:, gi]), real=sm(gt[m][:, gi]),
                    **{k.replace(' ', '_').replace('-', '_'): sm(P[k][m][:, gi]) for k in ('DEVO spatial', 'DEVO no-spatial', 'LR', 'Linear sc')})

# ── d: UMAP of DEVO-generated LUAD expression only, P1, coloured by the real paired target cell type ──
import umap
m = trans == 'AAH->LUAD'
rng = np.random.RandomState(0); idx = np.sort(rng.choice(m.sum(), min(6000, m.sum()), replace=False))
Z = P['DEVO spatial'][m][idx]; Z = PCA(50, random_state=0).fit_transform(Z - Z.mean(0))
U = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(Z)
pd.DataFrame(dict(umap1=U[:, 0], umap2=U[:, 1], celltype=[CTS[c] for c in te['ct1'][m][idx]])).to_csv(f'{OUT}/d_umap_generated_P1.csv', index=False)

# ── f: confusion matrix of the best model (k=15 classifier on training patients' LUAD spots, as 131); AAH and AIS patients pooled ──
luad = ORD.index('LUAD'); ref = np.unique(tr['i1'][tr['s1'] == luad])
ref = np.sort(np.random.RandomState(0).choice(ref, min(len(ref), 60000), replace=False))
knn = KNeighborsClassifier(n_neighbors=15, n_jobs=16).fit(np.asarray(X[ref]), ct_all[ref])
fm = np.isin(trans, ['AAH->LUAD', 'AIS->LUAD']); y = te['ct1'][fm]; keep = [c for c in range(len(CTS)) if (y == c).sum() >= MIN]
rows = []
for k in ('DEVO spatial', 'Real target expression'):
    p = knn.predict((P[k] if k in P else gt)[fm])
    for i in keep:
        for j in keep + [-1]:
            n = ((y == i) & ((p == j) if j >= 0 else ~np.isin(p, keep))).sum()
            rows.append(dict(model=k, real=CTS[i], predicted=CTS[j] if j >= 0 else 'Other', n=int(n), frac=n / (y == i).sum()))
pd.DataFrame(rows).to_csv(f'{OUT}/f_confusion.csv', index=False)

print('-> ', OUT)
