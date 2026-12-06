"""Step 4 of methods/4b_01_zebrafish_atlas_and_designs.md. Held-out set H4 ("later stages from early ones"): the late stages of five knockouts are held out. Seed 20261120.

Knockout choice (fixed before any model result): the 5 effect strata of make_splits_v2.py (splits/v2/T3.json, 'strata' / 'effect_ratio');
within each stratum keep knockouts with >= 3 measured stages, then those with the most measured stages, then one by a seeded
draw (rng 20261120, one draw per stratum in stratum order). The result is asserted in the code.
Given stages: 18 and 24 hpf when the knockout is measured there, else its first measured stage. Every later stage is held out.
Everything else as H1: all other conditions (controls at every stage, partner single knockouts) stay in training.
Tests appended to splits/v3/tests.csv (rows of tests 6 and 7 are replaced, all other rows are untouched):
  6_H4xS3  source = the knockout at its last given stage (source_kind S3); Devo one step + rollout through measured stages
  7_H4xS2  source = 18 hpf controls, plate-matched to the target (>= 300 cells, else pooled; flagged) (source_kind S2)

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/condition_table.csv, $DEVO_PAPER_WORK/zebrafish/splits/v2/T3.json, $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv (make_splits_v3.py)
Outputs: $DEVO_PAPER_WORK/zebrafish/splits/v3/H4.json, $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv (stored as source_data/zebrafish/tests.csv), $DEVO_PAPER_WORK/zebrafish/splits/v3/SPLITS_H4.md
Usage: python pipeline/zebrafish/data_prep/make_splits_h4.py     (run after make_splits_v3.py)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import json, numpy as np, pandas as pd, anndata as ad
O = f'{B}/splits/v3'; STAGES = [18, 24, 36, 48, 72]
v2 = json.load(open(f'{B}/splits/v2/T3.json')); tab = pd.read_csv(f'{B}/splits/condition_table.csv')
allc = [(r.ko, int(r.hpf)) for r in tab.itertuples()]
st = tab[tab.ko != 'control'].groupby('ko').hpf.apply(lambda x: sorted(int(v) for v in x)).to_dict()
rng = np.random.default_rng(20261120); pick = []
for s in v2['strata']:
    el = [k for k in s if len(st[k]) >= 3]; m = max(len(st[k]) for k in el)
    pick.append(str(rng.choice(sorted(k for k in el if len(st[k]) == m))))
assert pick == ['noto', 'mafba', 'tbx1', 'cdx4+cdx1a', 'tbx16+msgn1'], pick   # the draw is pinned
given = {k: ([18, 24] if {18, 24} <= set(st[k]) else st[k][:1]) for k in pick}
held = [f'{k}@{h}' for k in pick for h in st[k] if h not in given[k]]
train = sorted(f'{k}@{h}' for k, h in allc if f'{k}@{h}' not in set(held))
json.dump(dict(holdout='H4', seed=20261120, held_out=held, held_out_knockouts=pick, given_stages=given,
               effect_ratio={k: v2['effect_ratio'][k] for k in pick}, train=train,
               selection='v2 T3 strata; >=3 stages; most stages; seeded draw 20261120'), open(f'{O}/H4.json', 'w'), indent=1)
o = ad.read_h5ad(f'{B}/data/zscape_1925_lognorm.h5ad', backed='r').obs
cid = (o['ko'].astype(str) + '@' + o['hpf'].astype(str)).values
plate = o['Oligo'].astype(str).str.split('_').str[2].values; ctrl = o['is_control'].values.astype(bool); hpf = o['hpf'].values.astype(int)
cpl = pd.Series(plate[ctrl]).groupby(hpf[ctrl]).value_counts()
def ctrl_src(tgt, h):   # identical to make_splits_v3.ctrl_src
    pl = sorted(set(plate[cid == tgt])); ok = [p for p in pl if cpl.get((h, p), 0) > 0]
    n = sum(int(cpl.get((h, p), 0)) for p in ok)
    return (f'control@{h}~' + '+'.join(ok), True, n) if ok and n >= 300 else (f'control@{h}', False, int((cid == f'control@{h}').sum()))
rows = []
def add(test, tgt, src, kind, pm, n):
    k, h = tgt.split('@'); hs = int(src.split('@')[1].split('~')[0])
    rows.append(dict(test=test, holdout='H4', target=tgt, ko=k, hpf=int(h), source=src, source_kind=kind, source_hpf=hs,
                     plate_matched=pm, n_source_cells=n, rollout_path='>'.join(str(s) for s in STAGES if hs <= s <= int(h))))
for t in held:
    k = t.split('@')[0]; s = f'{k}@{given[k][-1]}'; add('6_H4xS3', t, s, 'S3', None, int((cid == s).sum()))
    s, pm, n = ctrl_src(t, 18); add('7_H4xS2', t, s, 'S2', pm, n)
T = pd.read_csv(f'{O}/tests.csv'); T = T[~T.test.isin(['6_H4xS3', '7_H4xS2'])]
T = pd.concat([T, pd.DataFrame(rows)], ignore_index=True); T.to_csv(f'{O}/tests.csv', index=False)
R = pd.DataFrame(rows)
L = ['# H4 few-shot rollout (scripts/make_splits_h4.py)', f'- knockouts: {pick}', f'- given stages: {given}',
     f'- held out ({len(held)}): {held}', f'- training conditions: {len(train)}', '', R.to_string(index=False)]
open(f'{O}/SPLITS_H4.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
