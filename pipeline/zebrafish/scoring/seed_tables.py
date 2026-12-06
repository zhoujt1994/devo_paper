"""Step 5 of methods/4b_03_zebrafish_heldout_combinations.md. Tables averaged over training seeds. Reads the tables of steps 3 and 4 of methods/4b_03_zebrafish_heldout_combinations.md and folds the training seeds: seed 42 =
'<arm>[_roll]', seeds 1 and 2 = '<arm>_s1[_roll]' / '<arm>_s2[_roll]'. Methods whose name contains '_es' are excluded
(none exists in a fresh run of this pipeline). References are single fits (their 3 draws are averaged in step 3 of methods/4b_03_zebrafish_heldout_combinations.md), n_seeds = 1.
Per (test, source, family): seed-level value = mean over targets for that seed; table = mean and sd over seeds.
Per target: mean over seeds. Paired comparisons among lat_sc / lat_ft / state / cellflow (one step) per (test, source): over
targets, seed-averaged score; paired t and Wilcoxon; gap against the seed spread = sqrt(sd_a^2 + sd_b^2) of the seed-level means.

Inputs:  $DEVO_PAPER_WORK/zebrafish/scores_v3/per_target.csv (step 3 of methods/4b_03_zebrafish_heldout_combinations.md), $DEVO_PAPER_WORK/zebrafish/scores_v3/traj_dev.csv (step 4 of methods/4b_03_zebrafish_heldout_combinations.md), $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/seed_summary.csv, seed_per_target.csv (stored as source_data/zebrafish/seed_per_target.csv),
         seed_paired.csv, seed_summary.md
Usage: python pipeline/zebrafish/scoring/seed_tables.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import re, numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon
B = f'{ZC.B}/scores_v3'
RX = re.compile(r'^(lat_ft|lat_sc|gene_ft|gene_sc|state|cellflow)(_s[12])?(_roll)?$')
def fam(m):
    x = RX.match(m)
    if not x: return m, 42, False
    return x.group(1) + (x.group(3) or ''), int(x.group(2)[2:]) if x.group(2) else 42, True
P = pd.read_csv(f'{B}/per_target.csv'); P = P[~P.method.str.contains('_es')]
P[['family', 'seed', 'model']] = P.method.apply(lambda m: pd.Series(fam(m)))
TD = pd.read_csv(f'{B}/traj_dev.csv'); TD = TD[~TD.method.str.contains('_es')]
_TS = pd.read_csv(f'{B}/../splits/v3/tests.csv')   # traj_dev 'source' = the source CONDITION; map it to the aggregator's source label
_TS['lab'] = np.where(_TS.source_kind == 'S2', 'S2@' + _TS.source_hpf.astype(str), _TS.source_kind)
TD = TD.merge(_TS[['test', 'target', 'source', 'lab']], on=['test', 'target', 'source'], how='left'); assert TD.lab.notna().all()
TD['source'] = TD.lab
TD[['family', 'seed', 'model']] = TD.method.apply(lambda m: pd.Series(fam(m)))
for an in ('avg_other_plate', 'avg_ctrl_plate'):
    t = TD[TD.avg == an][['test', 'source', 'target', 'family', 'seed', 'top50_r']].rename(columns={'top50_r': f'traj_{an}'})
    P = P.merge(t, on=['test', 'source', 'target', 'family', 'seed'], how='left')
MET = ['r_perp', 'edist_ctrlpca', 'delta_pearson_pop', 'proportion_corr', 'traj_avg_other_plate', 'traj_avg_ctrl_plate']
assert not P.duplicated(['test', 'source', 'target', 'family', 'seed']).any()
SL = P.groupby(['test', 'source', 'family', 'seed'])[MET].mean().reset_index()   # seed-level
rows = []
for (t, s, f), g in SL.groupby(['test', 'source', 'family']):
    r = dict(test=t, source=s, family=f, n_seeds=len(g), seeds=','.join(str(v) for v in sorted(g.seed)),
             n_targets=int(P[(P.test == t) & (P.source == s) & (P.family == f)].target.nunique()))
    for m in MET: r[m] = g[m].mean(); r[m + '_sd'] = g[m].std(ddof=1) if len(g) > 1 else np.nan
    rows.append(r)
S = pd.DataFrame(rows).sort_values(['test', 'source', 'r_perp'], ascending=[True, True, False]); S.to_csv(f'{B}/seed_summary.csv', index=False)
PT = P.groupby(['test', 'source', 'target', 'family'])[MET].mean().reset_index(); PT.to_csv(f'{B}/seed_per_target.csv', index=False)
CMP = ['lat_sc', 'lat_ft', 'state', 'cellflow']; pr = []
PM = ['r_perp', 'traj_avg_other_plate', 'traj_avg_ctrl_plate']   # the same paired test for the trajectory readout
for (t, s), g in PT.groupby(['test', 'source']):
  for pm in PM:
    w = g.pivot(index='target', columns='family', values=pm)
    for i, a in enumerate(CMP):
        for b in CMP[i + 1:]:
            if a not in w or b not in w: continue
            x = w[[a, b]].dropna(); d = x[a] - x[b]
            if len(x) < 3: continue
            sa = S[(S.test == t) & (S.source == s) & (S.family == a)]; sb = S[(S.test == t) & (S.source == s) & (S.family == b)]
            spread = float(np.sqrt(sa[pm + '_sd'].iloc[0] ** 2 + sb[pm + '_sd'].iloc[0] ** 2))
            try: wp = float(wilcoxon(x[a], x[b]).pvalue)
            except ValueError: wp = np.nan
            pr.append(dict(metric=pm, test=t, source=s, a=a, b=b, n_targets=len(x), gap=float(d.mean()), seed_spread=spread,
                           gap_over_spread=float(abs(d.mean()) / spread) if spread > 0 else np.nan, a_wins=int((d > 0).sum()),
                           t=float(ttest_rel(x[a], x[b]).statistic), p_t=float(ttest_rel(x[a], x[b]).pvalue), p_wilcoxon=wp,
                           n_seeds_a=int(sa.n_seeds.iloc[0]), n_seeds_b=int(sb.n_seeds.iloc[0])))
PR = pd.DataFrame(pr); PR.to_csv(f'{B}/seed_paired.csv', index=False)
with open(f'{B}/seed_summary.md', 'w') as f:
    cols = ['test', 'source', 'family', 'n_seeds', 'n_targets', 'r_perp', 'r_perp_sd', 'edist_ctrlpca', 'edist_ctrlpca_sd', 'traj_avg_other_plate', 'traj_avg_other_plate_sd']
    f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
    for _, r in S[cols].round(3).astype(str).iterrows(): f.write('| ' + ' | '.join(r.values) + ' |\n')
    f.write('\n\nPaired (seed-averaged, over targets; metric column)\n\n' + '| ' + ' | '.join(PR.columns) + ' |\n|' + '---|' * len(PR.columns) + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in PR.round(3).astype(str).values) + '\n')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
print(S[S.family.isin(CMP + ['lat_sc_roll', 'lat_ft_roll', 'ceiling', 'mean_other_ko', 'identity', 'last_effect', 'nearest_stage', 'neighbour_mean', 'ctrl_tgtstage', 'mean_same_ko'])][
    ['test', 'source', 'family', 'n_seeds', 'n_targets', 'r_perp', 'r_perp_sd', 'edist_ctrlpca', 'edist_ctrlpca_sd', 'traj_avg_other_plate', 'traj_avg_other_plate_sd']].round(3).to_string(index=False))
print(PR.round(3).to_string(index=False)); print('SEED_TABLES_DONE')
