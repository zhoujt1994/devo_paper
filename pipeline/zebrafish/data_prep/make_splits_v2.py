"""Step 4 of methods/4b_01_zebrafish_atlas_and_designs.md. Second split design: one fold per task, written before any training. Seed 20261120. Later steps use its T3 and
T3strict files: the five effect strata of the knockouts, the knockout drawn per stratum, and the group that shares a target gene.

  T1       = fold 0 of make_splits.py (14 knockout x stage targets; the rule 'every knockout keeps >= 1 training stage' is asserted)
  T3       = 5 knockouts, one per effect stratum: knockouts ranked by the mean (over their stages) energy-distance ratio
             to the control split-half null in the UMI-regressed control PCA (step 3 of methods/4b_01_zebrafish_atlas_and_designs.md, space pca_umi), split into 5 rank
             strata (5/5/5/4/4), one drawn per stratum with the seed. No model result is used.
  T3strict = the 5 knockouts of T3 + every knockout that shares a target gene with any of them (transitively)
  T4       = 48 hpf held out for every condition; source = the same condition at 36 hpf (foxi1 has no 36 hpf -> its
             source is control@36, flagged)
  T2a      = cdx4+cdx1a@24 from control@18
  T2b      = the targets of T1 above 18 hpf, source control@18
Source controls are plate-matched: control cells of the source stage whose embryo hash plate is one of the plates of the
target, written as condition id 'control@<h>~<P..>+<P..>' (zscape_common.rows_of understands the '~' filter). If the
plates of the target have no (or < 300) control cells at the source stage, the source is the pooled control@<h> and
the row is flagged plate_matched=false.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/condition_table.csv, $DEVO_PAPER_WORK/zebrafish/splits/T1.json (make_splits.py),
         $DEVO_PAPER_WORK/zebrafish/embedding/qc_ko_vs_ctrl_edist_umi.csv (step 3 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/splits/v2/{T1,T2a,T2b,T3,T3strict,T4}.json, $DEVO_PAPER_WORK/zebrafish/splits/v2/SPLITS.md, $DEVO_PAPER_WORK/zebrafish/splits/v2/source_controls.csv
Usage: python pipeline/zebrafish/data_prep/make_splits_v2.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import json, os, numpy as np, pandas as pd, anndata as ad
O = f'{B}/splits/v2'; os.makedirs(O, exist_ok=True)
SEED = 20261120; rng = np.random.default_rng(SEED)
o = ad.read_h5ad(f'{B}/data/zscape_1925_lognorm.h5ad', backed='r').obs
cid = (o['ko'].astype(str) + '@' + o['hpf'].astype(str)).values
plate = o['Oligo'].astype(str).str.split('_').str[2].values
tab = pd.read_csv(f'{B}/splits/condition_table.csv')
allc = [(r.ko, int(r.hpf)) for r in tab.itertuples()]; KO = sorted({k for k, _ in allc if k != 'control'})
stages_of = {k: sorted(h for kk, h in allc if kk == k) for k in KO}
cpl = pd.Series(plate[o['is_control'].values]).groupby([o['hpf'].values[o['is_control'].values]]).value_counts()
def src_ctrl(tgt, h_src, rows):
    pl = sorted(set(plate[cid == tgt.split('#')[0]]))
    n = {p: int(cpl.get((h_src, p), 0)) for p in pl}
    ok = [p for p in pl if n[p] > 0]
    if ok and sum(n[p] for p in ok) >= 300:
        s = f'control@{h_src}~' + '+'.join(ok); pm = True
    else:
        s = f'control@{h_src}'; pm = False
    rows.append(dict(target=tgt, source=s, plate_matched=pm, target_plates='+'.join(pl), n_source_ctrl_cells=sum(n[p] for p in ok) if pm else int((cid == f'control@{h_src}').sum())))
    return s
cfg = lambda k, h: f'{k}@{h}'
rows = []
def write(name, test, train, note, **extra):
    json.dump(dict(task=name, seed=SEED, note=note, test=test, train=sorted(train), **extra), open(f'{O}/{name}.json', 'w'), indent=1)
# T1
v1 = json.load(open(f'{B}/splits/T1.json'))['folds'][0]; t1 = [(t['ko'], t['hpf']) for t in v1['test']]
for k in KO: assert any((k, h) not in t1 for h in stages_of[k])
write('T1', [dict(target=cfg(k, h), ko=k, hpf=h, source=src_ctrl(cfg(k, h), h, rows)) for k, h in t1],
      [cfg(k, h) for k, h in allc if (k, h) not in t1], 'v1 T1 fold 0; source = plate-matched stage control')
# T2a / T2b
write('T2a', [dict(target='cdx4+cdx1a@24', ko='cdx4+cdx1a', hpf=24, source=src_ctrl('cdx4+cdx1a@24', 18, rows))],
      [cfg(k, h) for k, h in allc if (k, h) != ('cdx4+cdx1a', 24)], 'cdx4+cdx1a 24 hpf from 18 hpf; source = plate-matched 18 hpf control')
write('T2b', [dict(target=cfg(k, h), ko=k, hpf=h, source=src_ctrl(cfg(k, h), 18, rows)) for k, h in t1 if h > 18],
      [cfg(k, h) for k, h in allc if (k, h) not in t1], 'T1 targets > 18 hpf; same training set as T1; source = plate-matched 18 hpf control')
# T3 / T3strict
E = pd.read_csv(f'{B}/embedding/qc_ko_vs_ctrl_edist_umi.csv'); E = E[E.space == 'pca_umi']
eff = E.groupby('ko').ratio.mean().sort_values()
strata = np.array_split(list(eff.index), 5); pick = sorted(str(rng.choice(s)) for s in strata)
genes = {k: set(k.split('+')) for k in KO}; grp = set(pick); ch = True
while ch:
    ch = False
    for k in KO:
        if k not in grp and any(genes[k] & genes[g] for g in grp): grp.add(k); ch = True
for name, ho in [('T3', sorted(pick)), ('T3strict', sorted(grp))]:
    test = [dict(target=cfg(k, h), ko=k, hpf=h, source=src_ctrl(cfg(k, h), h, rows)) for k in ho for h in stages_of[k]]
    write(name, test, [cfg(k, h) for k, h in allc if k not in ho], f'held-out knockouts {ho}',
          held_out_knockouts=ho, strata=[list(s) for s in strata], effect_ratio={k: round(float(v), 3) for k, v in eff.items()})
# T4
test = []
for k, h in allc:
    if h != 48: continue
    src = cfg(k, 36) if (k, 36) in allc else src_ctrl(cfg(k, 48), 36, rows)
    test.append(dict(target=cfg(k, 48), ko=k, hpf=48, source=src, source_is_same_condition=(k, 36) in allc))
write('T4', test, [cfg(k, h) for k, h in allc if h != 48], '48 hpf held out for every condition; source = same condition at 36 hpf')
pd.DataFrame(rows).drop_duplicates().to_csv(f'{O}/source_controls.csv', index=False)
L = [f'# v2 pre-registered single folds (scripts/make_splits_v2.py, seed {SEED})\n']
for n in ['T1', 'T2a', 'T2b', 'T3', 'T3strict', 'T4']:
    d = json.load(open(f'{O}/{n}.json')); L.append(f'## {n}: {d["note"]}  ({len(d["test"])} targets, {len(d["train"])} training conditions)')
    L += [f'- {t["target"]}  <-  {t["source"]}' for t in d['test']]; L.append('')
L.append('T3 strata (by mean E-distance ratio, low -> high): ' + ' | '.join(', '.join(s) for s in strata))
open(f'{O}/SPLITS.md', 'w').write('\n'.join(L)); print('\n'.join(L))
