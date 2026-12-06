"""Step 1 of methods/5_05_aging_regional_rate.md: real age score per mouse x region (Figure S15F), from the atlas alone.

Age score of a cell = mean over the 50 age genes of sign x expression / SD (sign = direction of the age correlation of the section
mean over the training mice; SD over 50,000 training cells, seed 0), the same score that step 1 of methods/5_04_*.md attributes. Every cell of all 20
mice is scored; per cell type x region x mouse the mean over cells (groups with at least 20 cells). Per cell type a linear mixed
model on these means, score ~ age * region + batch with a random intercept per mouse (maximum likelihood), and likelihood-ratio tests
of the age x region terms and of all region terms.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy, meta.json, meta.parquet}; results/aging_rollout_h5ct/age_gene_ranking.csv (step 2 of methods/5_02_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/supp_niche/{l_region_age_score.csv, l_region_age_tests.csv, l_region_age_slopes.csv}
        (the first two -> source_data/aging/)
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
from scipy.stats import spearmanr, chi2
import statsmodels.formula.api as smf

R = os.path.join(WORK, 'datasets/aging_h5ct_fwd'); OUT = 'tables/supp_niche'
META = json.load(open(f'{R}/meta.json')); GENES = META['genes']; secs = pd.DataFrame(META['sections']).T; HELD = set(META['heldout_sections'])
X = np.load(f'{R}/X.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet')
mouse = M.mouse_id.astype(str).values; ct = M.celltype.astype(str).values; reg = M.niche.astype(str).str.split(' in ').str[1].values
batch = M.batch.astype(str).values
rng = np.random.RandomState(0)
rank = pd.read_csv('results/aging_rollout_h5ct/age_gene_ranking.csv').gene.values[:50]; gi = [GENES.index(g) for g in rank]
trm = [m for m in secs.index if m not in HELD]; ages = np.array([float(secs.loc[m, 'age']) for m in trm])
secmean = np.stack([np.asarray(X[np.where(mouse == m)[0][::5]])[:, gi].mean(0) for m in trm])
sgn = np.array([np.sign(spearmanr(secmean[:, k], ages)[0]) for k in range(len(gi))])
sdg = np.asarray(X[np.sort(rng.choice(np.where(np.isin(mouse, trm))[0], 50000, replace=False))])[:, gi].std(0) + 1e-3
w = sgn / sdg / len(gi)
score = np.concatenate([np.asarray(X[i:i + 200000])[:, gi] @ w for i in range(0, X.shape[0], 200000)])
CTS = ['Astrocyte', 'Neuron-Inhibitory', 'Microglia', 'Oligodendrocyte']
AGE = {m: float(secs.loc[m, 'age']) for m in secs.index}
d = pd.DataFrame(dict(mouse=mouse, celltype=ct, region=reg, batch=batch, score=score))
d = d[d.celltype.isin(CTS)]
G = d.groupby(['celltype', 'region', 'mouse']).agg(score=('score', 'mean'), n=('score', 'size'), batch=('batch', 'first')).reset_index()
G = G[G.n >= 20]; G['age'] = G.mouse.map(AGE); G['held'] = G.mouse.isin(HELD)
G.to_csv(f'{OUT}/l_region_age_score.csv', index=False)

tests, slopes = [], []
for c in CTS:
    g = G[G.celltype == c].copy(); g['age10'] = g.age / 10
    full = smf.mixedlm('score ~ age10 * C(region) + C(batch)', g, groups=g['mouse']).fit(reml=False)
    noint = smf.mixedlm('score ~ age10 + C(region) + C(batch)', g, groups=g['mouse']).fit(reml=False)
    noreg = smf.mixedlm('score ~ age10 + C(batch)', g, groups=g['mouse']).fit(reml=False)
    k_int = len(full.fe_params) - len(noint.fe_params); k_reg = len(full.fe_params) - len(noreg.fe_params)
    lr_i = 2 * (full.llf - noint.llf); lr_r = 2 * (full.llf - noreg.llf)
    tests.append(dict(celltype=c, n_points=len(g), n_regions=g.region.nunique(), LR_age_x_region=lr_i, df_age_x_region=k_int,
                      p_age_x_region=chi2.sf(lr_i, k_int), LR_region_all=lr_r, df_region_all=k_reg, p_region_all=chi2.sf(lr_r, k_reg)))
    for r_, gg in g.groupby('region'):                                          # per-region slope (score per 10 months), OLS on mouse means
        f = smf.ols('score ~ age10 + C(batch)', gg).fit() if gg.batch.nunique() > 1 else smf.ols('score ~ age10', gg).fit()
        slopes.append(dict(celltype=c, region=r_, n_mice=len(gg), slope_per_10mo=f.params['age10'], se=f.bse['age10'],
                           mean_score=gg.score.mean()))
T = pd.DataFrame(tests); T.to_csv(f'{OUT}/l_region_age_tests.csv', index=False)
S = pd.DataFrame(slopes); S.to_csv(f'{OUT}/l_region_age_slopes.csv', index=False)
pd.set_option('display.width', 200); print(T.round(4).to_string(index=False)); print(S.round(3).to_string(index=False))
