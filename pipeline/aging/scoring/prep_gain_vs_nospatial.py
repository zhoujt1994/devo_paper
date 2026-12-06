"""Step 7 of methods/5_04_aging_microenvironment_attribution.md: table of Figure S15B.

Per cell type: the error reduction by the own microenvironment (a_celltype_gain.csv, step 4 of methods/5_04_*.md) against the accuracy of Devo no spatial
in Figure 5 (Pearson r of predicted against real change over the 50 age genes, column `age` of b_group_dpcc.csv, averaged over the
rollouts that start at mice 7 and 57, their targets and the regions of the cell type). The accuracy of Devo spatial and the difference
are kept. The Spearman correlation over cell types is printed.

Input   $DEVO_PAPER_WORK/aging/tables/aging/b_group_dpcc.csv (step 3 of methods/5_03_*.md), tables/supp_niche/a_celltype_gain.csv (step 4 of methods/5_04_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/supp_niche/p_gain_vs_nospatial.csv   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os
os.chdir(WORK)
import pandas as pd
from scipy.stats import spearmanr, pearsonr
B = pd.read_csv('tables/aging/b_group_dpcc.csv'); B['celltype'] = B.niche.str.split(' in ').str[0]
B = B[B.start.astype(str).isin(['7', '57']) & B.model.isin(['DEVO spatial', 'DEVO no-spatial'])]
n_groups = B[B.model == 'DEVO no-spatial'].groupby('celltype').size().rename('n_groups')
A = B.groupby(['celltype', 'model'])['age'].mean().unstack().rename(columns={'DEVO no-spatial': 'acc_nospatial', 'DEVO spatial': 'acc_spatial'})
A['gap'] = A.acc_spatial - A.acc_nospatial
G = pd.read_csv('tables/supp_niche/a_celltype_gain.csv').set_index('celltype')
P = G.join(A, how='inner').join(n_groups).reset_index()
P.to_csv('tables/supp_niche/p_gain_vs_nospatial.csv', index=False)
for y in ['gain_type', 'gain_region']:
    for x in ['acc_nospatial', 'acc_spatial', 'gap']:
        r = spearmanr(P[x], P[y]); pr = pearsonr(P[x], P[y]); print(f'{y} vs {x}: Spearman {r[0]:.3f} P {r[1]:.4f} | Pearson {pr[0]:.3f} P {pr[1]:.4f}  n={len(P)}')
print(P[['celltype', 'gain_type', 'acc_nospatial', 'acc_spatial', 'gap', 'n_groups']].round(3).to_string(index=False))
