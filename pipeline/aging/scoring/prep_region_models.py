"""Step 2 of methods/5_05_aging_regional_rate.md: nested models of the real age score and the curves of Figure S15F.

Per cell type, three nested ordinary-least-squares models of the mouse x region means of step 1 of methods/5_05_*.md: score ~ C(mouse);
+ C(region); + age:C(region). F-tests of the nested models; the test of the third against the second model is the P value of the
panel. LOESS curves (fraction 0.8) with a band from 1,000 bootstrap resamples of mice (seed 0) per cell type x region.

Input   $DEVO_PAPER_WORK/aging/tables/supp_niche/l_region_age_score.csv (step 1 of methods/5_05_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/supp_niche/{m_region_model_fit.csv, l_region_age_tests_fixedeffects.csv,
        l_region_age_fit_lines.csv}   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os
os.chdir(WORK)
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

L = pd.read_csv('tables/supp_niche/l_region_age_score.csv', dtype={'mouse': str}); L['age10'] = L.age / 10
rows, fe = [], []
for c, g in L.groupby('celltype'):
    m0 = smf.ols('score ~ C(mouse)', g).fit(); m1 = smf.ols('score ~ C(mouse) + C(region)', g).fit()
    m2 = smf.ols('score ~ C(mouse) + C(region) + age10:C(region)', g).fit()
    a10, a21 = anova_lm(m0, m1), anova_lm(m1, m2)
    for name, m in [('Mouse only', m0), ('+ region', m1), ('+ region aging slope', m2)]:
        rows.append(dict(celltype=c, model=name, n_points=int(m.nobs), df_model=m.df_model, r2=m.rsquared, r2_adj=m.rsquared_adj,
                         F_vs_previous=None, p_vs_previous=None))
    rows[-2].update(F_vs_previous=a10.F[1], p_vs_previous=a10['Pr(>F)'][1], df_num=a10.df_diff[1], df_den=a10.df_resid[1])
    rows[-1].update(F_vs_previous=a21.F[1], p_vs_previous=a21['Pr(>F)'][1], df_num=a21.df_diff[1], df_den=a21.df_resid[1])
    fe.append(dict(celltype=c, F_age_x_region=a21.F[1], df_num=a21.df_diff[1], df_den=a21.df_resid[1], p_age_x_region=a21['Pr(>F)'][1]))
R = pd.DataFrame(rows); R.to_csv('tables/supp_niche/m_region_model_fit.csv', index=False)
pd.DataFrame(fe).to_csv('tables/supp_niche/l_region_age_tests_fixedeffects.csv', index=False)
pd.set_option('display.width', 200); print(R.to_string(index=False)); print(pd.DataFrame(fe).to_string(index=False))

# l (fitted curves): LOESS of the age score over age per cell type x region (statsmodels lowess: local linear, frac 0.8, no robustness
# iterations), evaluated on 50 ages over that region's age range; 95% band = 2.5-97.5 percentiles over 1,000 bootstrap resamples of the mice.
# Output: l_region_age_fit_lines.csv (Figure S15F)
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
FRAC, NB = 0.8, 1000; rng = np.random.RandomState(0); fl = []
for (c, r_), g in L.groupby(['celltype', 'region']):
    if len(g) < 5: continue
    x_, y_ = g.age.values, g.score.values; xs = np.linspace(x_.min(), x_.max(), 50)
    fit = lowess(y_, x_, frac=FRAC, it=0, xvals=xs)
    bs = np.full((NB, len(xs)), np.nan)
    for b in range(NB):
        i = rng.randint(0, len(x_), len(x_))
        if np.unique(x_[i]).size < 4: continue
        with np.errstate(all='ignore'): bs[b] = lowess(y_[i], x_[i], frac=FRAC, it=0, xvals=xs)
    fl.append(pd.DataFrame(dict(celltype=c, region=r_, n_points=len(x_), age=xs, fit=fit, ci_low=np.nanpercentile(bs, 2.5, 0),
                                ci_high=np.nanpercentile(bs, 97.5, 0), method=f'LOESS frac={FRAC}, bootstrap {NB}')))
pd.concat(fl).to_csv('tables/supp_niche/l_region_age_fit_lines.csv', index=False); print('curves written', len(fl))
