"""Step 2 of methods/5_04_aging_microenvironment_attribution.md: tests of the own-microenvironment substitution and summary of the attributions.

From ig.pkl and ig_perm.pkl of step 1 of methods/5_04_*.md: per cell and output, the squared error to the real target with the own microenvironment,
with the microenvironment of another cell of the same group (mean over 5 draws) and with the typical one. Per group (start x cell
type) and pooled: relative error reduction 1 - SSE_own / SSE_other, one-sided Wilcoxon signed-rank test over cells, Benjamini-Hochberg
over groups; for the single-gene outputs the same per gene, tested over genes. For aging also the swap within the same cell type and
region. Further: top genes of the microenvironment by mean |IG| for the age score; share of |IG| on the same gene; eta^2 of the brain
region on the microenvironment of 40,000 cells of the training mice 53, 1, 61, 11 (seed 0) per gene; the per-group gain against the
difference between Devo spatial and Devo no spatial of step 3 of methods/5_03_*.md.

Command  python 151_niche_ig_report.py aging
Input    $DEVO_PAPER_WORK/aging/results/niche_ig/aging/{ig.pkl, ig_perm.pkl} (step 1 of methods/5_04_*.md); datasets/aging_h5ct_fwd/{X.npy, nbr_idx48.npy,
         meta.parquet}; tables/aging/b_group_dpcc.csv (step 3 of methods/5_03_*.md)
Output   $DEVO_PAPER_WORK/aging/results/niche_ig/aging/{own_niche_tests.csv, region_eta2.csv, own_niche_pergene.csv,
         top_niche_genes_score.csv, self_vs_cross.csv, own_niche_vs_figure_gap.csv}   (the first two -> source_data/aging/)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
MODE = sys.argv[1]                                   # 'aging' (the paper) or 'lung' (not used by any table of the paper)
WORK = str(_WORK / MODE)   # run directory of the chain: datasets/, results/, tables/, <run>/
import os, sys, json, pickle, warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8'); os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
from statsmodels.stats.multitest import multipletests

IN = f'results/niche_ig/{MODE}'
D = pickle.load(open(f'{IN}/ig.pkl', 'rb')); PP = pickle.load(open(f'{IN}/ig_perm.pkl', 'rb'))
info, QN, GENES = D['info'].astype({c: str for c in D['info'].columns if c != 'cell'}), D['outputs'], D['genes']; IG = D['IG']
Y1, Y0, YR = D['y_niche'], D['y_base'], D['y_real']
assert np.allclose(PP['y_niche'], Y1, atol=1e-3 * np.abs(Y1).max()), 'perm run does not reproduce y_niche (seed/batching)'
YPc = PP['y_perm']['celltype']                                    # (NP, N, Q)
nsc = sum(q.endswith('score') for q in QN); GQ = QN[nsc:]
print(f"{MODE}: {len(info)} cells, {len(QN)} outputs; completeness relative error median {np.median(D['completeness_err']):.3f}")
if MODE == 'lung':
    info['group'] = info.patient + '|' + info.celltype
    info['score_q'] = [QN.index(f'{t} score') for t in info.transition]
else:
    info['group'] = info.start + '|' + info.celltype
    info['score_q'] = 0
sq = info.score_q.values; idx = np.arange(len(info))
pick = lambda A: A[idx, sq] if A.ndim == 2 else A[:, idx, sq]
s1, s0, sr, sp = pick(Y1), pick(Y0), pick(YR), pick(YPc)        # score output per cell
e_own = (sr - s1) ** 2; e_base = (sr - s0) ** 2; e_perm = ((sr[None] - sp) ** 2).mean(0)
eg_own = (YR[:, nsc:] - Y1[:, nsc:]) ** 2; eg_perm = ((YR[None, :, nsc:] - YPc[:, :, nsc:]) ** 2).mean(0)
eg_base = (YR[:, nsc:] - Y0[:, nsc:]) ** 2

rows = []
for g, w in info.groupby('group').indices.items():
    r = dict(group=g, n=len(w))
    r['score: niche effect / predicted change'] = np.abs(s1[w] - s0[w]).mean() / (np.abs(s1[w] - pick(D['y_src'])[w]).mean() + 1e-9)
    r['score: error reduction vs other niche'] = 1 - e_own[w].sum() / e_perm[w].sum()
    r['score: error reduction vs typical niche'] = 1 - e_own[w].sum() / e_base[w].sum()
    r['score: p (Wilcoxon, own < other)'] = wilcoxon(e_perm[w], e_own[w], alternative='greater').pvalue
    gred = 1 - eg_own[w].sum(0) / (eg_perm[w].sum(0) + 1e-12)
    r['genes: median error reduction vs other niche'] = np.median(gred)
    r['genes: fraction improved'] = (gred > 0).mean()
    r['genes: p (Wilcoxon over genes, > 0)'] = wilcoxon(gred, alternative='greater').pvalue
    r['genes: median error reduction vs typical niche'] = np.median(1 - eg_own[w].sum(0) / (eg_base[w].sum(0) + 1e-12))
    rows.append(r)
T1 = pd.DataFrame(rows)
for c in ['score: p (Wilcoxon, own < other)', 'genes: p (Wilcoxon over genes, > 0)']:
    T1[c.replace('p (', 'BH q (')] = multipletests(T1[c], method='fdr_bh')[1]
# pooled
gred_all = 1 - eg_own.sum(0) / eg_perm.sum(0)
pooled = dict(group='all', n=len(info), **{'score: error reduction vs other niche': 1 - e_own.sum() / e_perm.sum(),
              'score: error reduction vs typical niche': 1 - e_own.sum() / e_base.sum(),
              'score: p (Wilcoxon, own < other)': wilcoxon(e_perm, e_own, alternative='greater').pvalue,
              'genes: median error reduction vs other niche': np.median(gred_all), 'genes: fraction improved': (gred_all > 0).mean(),
              'genes: p (Wilcoxon over genes, > 0)': wilcoxon(gred_all, alternative='greater').pvalue})
T1 = pd.concat([pd.DataFrame([pooled]), T1], ignore_index=True)
if MODE == 'aging':                                               # same-region null: niche from a cell of the same cell type AND region
    ypn = pick(PP['y_perm']['niche']); e_pn = ((sr[None] - ypn) ** 2).mean(0)
    egn = ((YR[None, :, nsc:] - PP['y_perm']['niche'][:, :, nsc:]) ** 2).mean(0)
    T1.loc[0, 'score: error reduction vs other niche, same region'] = 1 - e_own.sum() / e_pn.sum()
    T1.loc[0, 'score: p same region'] = wilcoxon(e_pn, e_own, alternative='greater').pvalue
    gr2 = 1 - eg_own.sum(0) / egn.sum(0)
    T1.loc[0, 'genes: median error reduction, same region'] = np.median(gr2)
    T1.loc[0, 'genes: p same region'] = wilcoxon(gr2, alternative='greater').pvalue
T1.to_csv(f'{IN}/own_niche_tests.csv', index=False)
pd.DataFrame(dict(gene=GQ, error_reduction_vs_other=gred_all, error_reduction_vs_typical=1 - eg_own.sum(0) / eg_base.sum(0))
             ).sort_values('error_reduction_vs_other', ascending=False).to_csv(f'{IN}/own_niche_pergene.csv', index=False)
with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 28):
    print(T1.round(4).to_string(index=False))

# ── 2 top niche genes for the score output ─────────────────────────────────
A = np.stack([IG[i, q].astype(np.float32) for i, q in zip(idx, sq)])   # (N, G)
top = []
for g, w in list(info.groupby('group').indices.items()) + [('all', idx)]:
    m_abs = np.abs(A[w]).mean(0); m_sgn = A[w].mean(0); tot = m_abs.sum()
    o = np.argsort(-m_abs)[:10]
    for k, j in enumerate(o):
        top.append(dict(group=g, rank=k + 1, niche_gene=GENES[j], mean_abs_IG=m_abs[j], share_of_total=m_abs[j] / tot,
                        mean_signed_IG=m_sgn[j], direction='raises score' if m_sgn[j] > 0 else 'lowers score'))
TOP = pd.DataFrame(top); TOP.to_csv(f'{IN}/top_niche_genes_score.csv', index=False)
print(TOP[TOP.group == 'all'].round(5).to_string(index=False))
# concentration: share of |IG| in the top 10 / top 50 genes (all cells)
m_abs_all = np.abs(A).mean(0); srt = np.sort(m_abs_all)[::-1]
print(f"score |IG| share: top 10 genes {srt[:10].sum() / srt.sum():.3f}, top 50 {srt[:50].sum() / srt.sum():.3f} of {len(GENES)}")

# ── 3 self vs cross ────────────────────────────────────────────────────────
selfsh = []
for q, gname in enumerate(GQ):
    j = GENES.index(gname); a = np.abs(IG[:, nsc + q].astype(np.float32)).mean(0)
    selfsh.append(dict(gene=gname, self_share=a[j] / a.sum(), self_rank=int((a > a[j]).sum()) + 1,
                       top_cross=', '.join(GENES[k] for k in np.argsort(-a)[:4] if k != j)[:60]))
SS = pd.DataFrame(selfsh); SS.to_csv(f'{IN}/self_vs_cross.csv', index=False)
print(f"self share of |IG| for single-gene outputs: median {SS.self_share.median():.3f}; self gene ranked 1st in {(SS.self_rank == 1).mean():.2f}")

# ── 4 aging: region specificity of top niche genes ────────────────────────
if MODE == 'aging':
    R = os.path.join(WORK, 'datasets/aging_h5ct_fwd')
    X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx48.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet')
    mouse = M.mouse_id.astype(str).values; reg = M.niche.astype(str).str.split(' in ').str[1].values
    w = np.where(np.isin(mouse, ['53', '1', '61', '11']))[0]; w = np.sort(np.random.RandomState(0).choice(w, 40000, replace=False))
    nb = np.asarray(X[np.asarray(NB[w])]).mean(1); rg = reg[w]
    mu = nb.mean(0); ssb = sum((rg == r).sum() * (nb[rg == r].mean(0) - mu) ** 2 for r in np.unique(rg)); eta2 = ssb / (((nb - mu) ** 2).sum(0) + 1e-12)
    ETA = pd.Series(eta2, index=GENES)
    TOP['region_eta2'] = TOP.niche_gene.map(ETA)
    TOP.to_csv(f'{IN}/top_niche_genes_score.csv', index=False)
    rho = spearmanr(m_abs_all, eta2)
    dev_ = np.abs(D['nbm'].astype(np.float32) - D['base'].astype(np.float32)).mean(0)
    print(f"region eta^2: top-10 IG genes mean {ETA[TOP[TOP.group == 'all'].niche_gene].mean():.3f} vs all genes {eta2.mean():.3f} "
          f"(top-10 by niche deviation alone: {np.sort(eta2[np.argsort(-dev_)[:10]]).mean():.3f}); Spearman(|IG|, eta^2) = {rho[0]:.3f}, P = {rho[1]:.1e}")
    pd.Series(eta2, index=GENES, name='region_eta2').to_csv(f'{IN}/region_eta2.csv')

# ── 5 link to the figure's spatial - no-spatial gap ────────────────────────
if MODE == 'lung':
    B = pd.read_csv('tables/lung/b_celltype_dpcc.csv')
    B = B[B.model.isin(['DEVO spatial', 'DEVO no-spatial'])].pivot_table(index=['transition', 'celltype'], columns='model', values='pcc')
    gap = (B['DEVO spatial'] - B['DEVO no-spatial']).rename('figure gap (spatial - no spatial)').reset_index()
    gap['group'] = gap.transition.map({'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3'}) + '|' + gap.celltype
else:
    B = pd.read_csv('tables/aging/b_group_dpcc.csv'); B['celltype'] = B.niche.str.split(' in ').str[0]
    B = B[B.start.astype(str).isin(['7', '57']) & B.model.isin(['DEVO spatial', 'DEVO no-spatial'])]
    B = B.groupby(['start', 'celltype', 'model'])['age'].mean().unstack()
    gap = (B['DEVO spatial'] - B['DEVO no-spatial']).rename('figure gap (spatial - no spatial)').reset_index()
    gap['group'] = gap.start.astype(str) + '|' + gap.celltype
L = T1.merge(gap[['group', 'figure gap (spatial - no spatial)']], on='group')
if len(L) >= 5:
    for c in ['score: error reduction vs other niche', 'genes: median error reduction vs other niche']:
        r_ = spearmanr(L[c], L['figure gap (spatial - no spatial)']); print(f"Spearman({c}, figure gap) = {r_[0]:.3f}, P = {r_[1]:.3f}, n = {len(L)}")
L.to_csv(f'{IN}/own_niche_vs_figure_gap.csv', index=False)
print('written to', IN)
