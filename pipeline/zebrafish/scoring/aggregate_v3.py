"""Step 3 of methods/4b_03_zebrafish_heldout_combinations.md. Tables of step 2 of methods/4b_03_zebrafish_heldout_combinations.md, one row per (test, source, method) and one row per target.
Tags are '<z3|zm>_<testshort>_<sourcetag>_<method>[_d<draw>]'. Metrics of the common scorer are aggregated by the rule of
the embryo benchmark (PERCT and MIN_NGEN of ac_load.py; per cell type: n_gen >= 30, mean per (target, cell type) over draws,
then mean; population: mean per target, then mean). Further metrics: mean over draws per target, then over targets.

Inputs:  $DEVO_PAPER_WORK/zebrafish/scores_v3/ac/<test>.csv, $DEVO_PAPER_WORK/zebrafish/scores_v3/extra/<test>.csv (step 2 of methods/4b_03_zebrafish_heldout_combinations.md), $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/summary.csv, summary.md, per_target.csv
Usage: python pipeline/zebrafish/scoring/aggregate_v3.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, sys, glob, re, numpy as np, pandas as pd
from ac_load import PERCT, MIN_NGEN
FIG2 = ['delta_pearson', 'delta_pearson_pop', 'fc_pearson', 'fc_pearson_pop', 'proportion_corr', 'pearson', 'r2', 'ct_coverage_ratio']
EXTRA = ['edist_ctrlpca', 'cf_ct_acc', 'ct_lfc_r', 'r_perp']
def method(t): return re.sub(r'_d\d$', '', t.split('_', 3)[3])
TESTS = ['1_H1xS1', '2_H1xS2', '3_H2xS1', '3_H2strictxS1', '4_H3xS3', '5_H3xS2', '6_H4xS3', '7_H4xS2']   # explicit: the dir also holds the scorer's in-flight temp files
ac = pd.concat([pd.read_csv(f'{B}/scores_v3/ac/{t}.csv') for t in TESTS if os.path.exists(f'{B}/scores_v3/ac/{t}.csv')], ignore_index=True)
ex = pd.concat([pd.read_csv(f'{B}/scores_v3/extra/{t}.csv') for t in TESTS if os.path.exists(f'{B}/scores_v3/extra/{t}.csv')], ignore_index=True)
_TS = pd.read_csv(f'{B}/splits/v3/tests.csv')[['test', 'target', 'source', 'source_kind', 'source_hpf']].rename(columns={'target': 'tgt'}).astype(str)
for d in (ac, ex):
    d['method'] = d.model.map(method); d['tgt'] = d.target.astype(str).str.split('#').str[0]
    # one row per source TYPE: S1 (same-stage plate-matched controls; its stage differs per target), S2@<hpf>, S3 (ko@36)
    _k = d[['test', 'tgt', 'source']].astype(str).merge(_TS, how='left', on=['test', 'tgt', 'source'])
    assert _k.source_kind.notna().all(), _k[_k.source_kind.isna()].head()
    d['src'] = np.where(_k.source_kind.values == 'S2', 'S2@' + _k.source_hpf.astype(str).values, _k.source_kind.values)
def val(s, m):
    if m in PERCT:
        s = s[s.n_gen >= MIN_NGEN]; v = s.groupby(['tgt', 'cell_type'])[m].mean()
    else:
        v = s.groupby(['tgt', 'model'])[m].mean().groupby('tgt').mean()
    v = v.dropna(); return float(v.mean()) if len(v) else np.nan
rows, pt = [], []
for (test, src, meth), s in ac.groupby(['test', 'src', 'method']):
    e = ex[(ex.test == test) & (ex.src == src) & (ex.method == meth)]
    r = dict(test=test, source=src, method=meth, n_targets=s.tgt.nunique(), **{m: val(s, m) for m in FIG2})
    for m in EXTRA:
        v = e.groupby('tgt')[m].mean().dropna(); r[m] = float(v.mean()) if len(v) else np.nan
    rows.append(r)
    for t, st in s.groupby('tgt'):
        pt.append(dict(test=test, source=src, method=meth, target=t, **{m: val(st, m) for m in FIG2},
                       **{m: float(e[e.tgt == t][m].mean()) for m in EXTRA}))
S = pd.DataFrame(rows); S.to_csv(f'{B}/scores_v3/summary.csv', index=False); pd.DataFrame(pt).to_csv(f'{B}/scores_v3/per_target.csv', index=False)
cols = ['test', 'source', 'method', 'n_targets'] + FIG2 + EXTRA; T = S[cols].round(3).astype(str)
with open(f'{B}/scores_v3/summary.md', 'w') as f:
    f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
    for _, r in T.iterrows(): f.write('| ' + ' | '.join(r.values) + ' |\n')
print(S[cols].round(3).to_string(index=False))
