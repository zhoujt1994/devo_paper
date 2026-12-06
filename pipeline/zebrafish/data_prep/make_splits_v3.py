"""Step 4 of methods/4b_01_zebrafish_atlas_and_designs.md. Final design of the benchmark: held-out set H x source S. Seed 20261120; all choices are fixed here.

Held-out sets (each = one training per model):
  H1  14 knockout x stage conditions, including cdx4+cdx1a@24 = fold 3 of T1 (make_splits.py; every knockout keeps >= 1 stage)
  H2  5 knockouts, one per effect stratum (= T3 of make_splits_v2.py: cdx4, egr2b, smo, tbxta, zc4h2)
  H2strict  H2 + every knockout that shares a target gene (cdx4+cdx1a)
  H3  every 48 hpf condition, controls included
Sources:  S1 same-stage plate-matched controls; S2 earlier-stage controls (18 hpf; for H3 also 24 hpf), plate-matched where the
  plates of the target have >= 300 control cells at that stage, else pooled (flagged); S3 same knockout at 36 hpf (H3 only).
Tests: 1 H1xS1, 2 H1xS2 (targets > 18 hpf), 3 H2/H2strict x S1, 4 H3xS3 (conditions measured at 36 hpf; foxi1 has none ->
  not in test 4), 5 H3xS2 (from 18 and from 24 hpf). Devo: one step, and rollout through the measured intermediate stages
  (18 -> 24 -> 36 -> 48 -> 72) whenever the source stage differs from the target stage.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/condition_table.csv, $DEVO_PAPER_WORK/zebrafish/splits/T1.json (make_splits.py),
         $DEVO_PAPER_WORK/zebrafish/splits/v2/T3.json, $DEVO_PAPER_WORK/zebrafish/splits/v2/T3strict.json (make_splits_v2.py)
Outputs: $DEVO_PAPER_WORK/zebrafish/splits/v3/{H1,H2,H2strict,H3}.json (training lists), $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv (one row per test x target x
         source; make_splits_h4.py appends the rows of H4), $DEVO_PAPER_WORK/zebrafish/splits/v3/SPLITS.md
Usage: python pipeline/zebrafish/data_prep/make_splits_v3.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import json, os, numpy as np, pandas as pd, anndata as ad
O = f'{B}/splits/v3'; os.makedirs(O, exist_ok=True)
o = ad.read_h5ad(f'{B}/data/zscape_1925_lognorm.h5ad', backed='r').obs
cid = (o['ko'].astype(str) + '@' + o['hpf'].astype(str)).values
plate = o['Oligo'].astype(str).str.split('_').str[2].values
ctrl = o['is_control'].values.astype(bool); hpf = o['hpf'].values.astype(int)
tab = pd.read_csv(f'{B}/splits/condition_table.csv'); allc = [(r.ko, int(r.hpf)) for r in tab.itertuples()]
KO = sorted({k for k, _ in allc if k != 'control'}); STAGES = [18, 24, 36, 48, 72]
cpl = pd.Series(plate[ctrl]).groupby(hpf[ctrl]).value_counts()
def ctrl_src(tgt, h):
    pl = sorted(set(plate[cid == tgt]))
    ok = [p for p in pl if cpl.get((h, p), 0) > 0]
    n = sum(int(cpl.get((h, p), 0)) for p in ok)
    return (f'control@{h}~' + '+'.join(ok), True, n) if ok and n >= 300 else (f'control@{h}', False, int((cid == f'control@{h}').sum()))
c = lambda k, h: f'{k}@{h}'
H = {}
v1 = json.load(open(f'{B}/splits/T1.json'))['folds'][3]; H1 = [(t['ko'], t['hpf']) for t in v1['test']]
assert ('cdx4+cdx1a', 24) in H1
for k in KO: assert any((k, h) not in H1 for kk, h in allc if kk == k)
H['H1'] = dict(held_out=[c(*x) for x in H1])
v2 = json.load(open(f'{B}/splits/v2/T3.json')); v2s = json.load(open(f'{B}/splits/v2/T3strict.json'))
H['H2'] = dict(held_out=[c(k, h) for k, h in allc if k in v2['held_out_knockouts']], held_out_knockouts=v2['held_out_knockouts'],
               selection='v2 T3: one knockout per E-distance stratum, seed 20261120', strata=v2['strata'])
H['H2strict'] = dict(held_out=[c(k, h) for k, h in allc if k in v2s['held_out_knockouts']], held_out_knockouts=v2s['held_out_knockouts'])
H['H3'] = dict(held_out=[c(k, h) for k, h in allc if h == 48])
for n, d in H.items():
    d['train'] = sorted(c(k, h) for k, h in allc if c(k, h) not in set(d['held_out']))
    json.dump(dict(holdout=n, seed=20261120, **d), open(f'{O}/{n}.json', 'w'), indent=1)
rows = []
def add(test, hold, tgt, src, kind, pm=None, n=None):
    k, h = tgt.split('@'); hs = int(src.split('@')[1].split('~')[0])
    rows.append(dict(test=test, holdout=hold, target=tgt, ko=k, hpf=int(h), source=src, source_kind=kind, source_hpf=hs,
                     plate_matched=pm, n_source_cells=n, rollout_path='>'.join(str(s) for s in STAGES if hs <= s <= int(h)) if hs != int(h) else ''))
for t in H['H1']['held_out']:
    s, pm, n = ctrl_src(t, int(t.split('@')[1])); add('1_H1xS1', 'H1', t, s, 'S1', pm, n)
    if int(t.split('@')[1]) > 18:
        s, pm, n = ctrl_src(t, 18); add('2_H1xS2', 'H1', t, s, 'S2', pm, n)
for hold in ('H2', 'H2strict'):
    for t in H[hold]['held_out']:
        s, pm, n = ctrl_src(t, int(t.split('@')[1])); add(f'3_{hold}xS1', hold, t, s, 'S1', pm, n)
for t in H['H3']['held_out']:
    k = t.split('@')[0]
    if (k, 36) in allc: add('4_H3xS3', 'H3', t, c(k, 36), 'S3', None, int((cid == c(k, 36)).sum()))
    for h0 in (18, 24):
        s, pm, n = ctrl_src(t, h0); add('5_H3xS2', 'H3', t, s, 'S2', pm, n)
T = pd.DataFrame(rows); T.to_csv(f'{O}/tests.csv', index=False)
L = ['# v3 holdouts x sources (scripts/make_splits_v3.py)\n']
for n, d in H.items(): L.append(f'- {n}: {len(d["held_out"])} held out, {len(d["train"])} training conditions: {", ".join(d["held_out"])}')
L.append('\n' + T.groupby('test').agg(n=('target', 'size'), plate_matched=('plate_matched', lambda x: f'{int((x==True).sum())}/{int(x.notna().sum())}')).to_string())
open(f'{O}/SPLITS.md', 'w').write('\n'.join(L)); print('\n'.join(L))
