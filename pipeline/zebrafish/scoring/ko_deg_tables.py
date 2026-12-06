"""Step 6 of methods/4b_03_zebrafish_heldout_combinations.md. Average the knockout-effect scores of ko_deg.py over training seeds, with the convention of step 5 of methods/4b_03_zebrafish_heldout_combinations.md:
seed-level value = mean over targets; table = mean and sd over the 3 seeds; per target = mean over seeds.
Paired comparisons: two-sided Wilcoxon signed-rank test over targets on seed-averaged scores (lat_sc against every other family).

Inputs:  $DEVO_PAPER_WORK/zebrafish/scores_v3/ko_deg/*.csv (step 6 of methods/4b_03_zebrafish_heldout_combinations.md, all 8 tests), $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/ko_deg_summary.csv, ko_deg_per_target.csv (stored as source_data/zebrafish/ko_deg_per_target.csv),
         ko_deg_paired.csv
Usage: python pipeline/zebrafish/scoring/ko_deg_tables.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import re, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
B = f'{ZC.B}/scores_v3'
RX = re.compile(r'^(lat_ft|lat_sc|gene_ft|gene_sc|state|cellflow)(_s[12])?(_roll)?$')
def fam(m):
    x = RX.match(m)
    return (x.group(1) + (x.group(3) or ''), int(x.group(2)[2:]) if x.group(2) else 42) if x else (m, 42)
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{B}/ko_deg/*.csv'))], ignore_index=True)
D = D[~D.method.str.contains('_es')]
TS = pd.read_csv(f'{B}/../splits/v3/tests.csv'); TS['lab'] = np.where(TS.source_kind == 'S2', 'S2@' + TS.source_hpf.astype(str), TS.source_kind)
D = D.merge(TS[['test', 'target', 'source', 'lab']], on=['test', 'target', 'source'], how='left'); assert D.lab.notna().all()
D['source'] = D.lab; D[['family', 'seed']] = D.method.apply(lambda m: pd.Series(fam(m)))
MET = ['deg50_r', 'deg50_r2']
assert not D.duplicated(['test', 'source', 'target', 'family', 'seed']).any()
SL = D.groupby(['test', 'source', 'family', 'seed'])[MET].mean().reset_index()
rows = []
for (t, s, f), g in SL.groupby(['test', 'source', 'family']):
    r = dict(test=t, source=s, family=f, n_seeds=len(g), n_targets=int(D[(D.test == t) & (D.source == s) & (D.family == f)].target.nunique()))
    for m in MET: r[m] = g[m].mean(); r[m + '_sd'] = g[m].std(ddof=1) if len(g) > 1 else np.nan
    rows.append(r)
S = pd.DataFrame(rows).sort_values(['test', 'source', 'deg50_r'], ascending=[True, True, False]); S.to_csv(f'{B}/ko_deg_summary.csv', index=False)
PT = D.groupby(['test', 'source', 'target', 'family'])[MET].mean().reset_index(); PT.to_csv(f'{B}/ko_deg_per_target.csv', index=False)
pr = []
for (t, s), g in PT.groupby(['test', 'source']):
    w = g.pivot(index='target', columns='family', values='deg50_r')
    for a_ in ['lat_sc', 'lat_sc_roll']:
        if a_ not in w: continue
        for b_ in w.columns:
            if b_ == a_: continue
            x = w[[a_, b_]].dropna()
            if len(x) < 5: continue
            dd = x[a_] - x[b_]
            p = wilcoxon(x[a_], x[b_]).pvalue if (dd != 0).any() else np.nan
            pr.append(dict(test=t, source=s, a=a_, b=b_, n=len(x), mean_a=x[a_].mean(), mean_b=x[b_].mean(), n_a_better=int((dd > 0).sum()), wilcoxon_p=p))
pd.DataFrame(pr).to_csv(f'{B}/ko_deg_paired.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 400)
print(S[['test', 'source', 'family', 'n_seeds', 'n_targets', 'deg50_r', 'deg50_r_sd', 'deg50_r2']].round(3).to_string())
P = pd.DataFrame(pr); print(P[P.b.isin(['state', 'cellflow', 'lat_ft', 'nearest_stage', 'mean_other_ko', 'identity', 'last_effect', 'lat_sc'])].round(4).to_string())
