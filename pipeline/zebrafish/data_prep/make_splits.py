"""Step 4 of methods/4b_01_zebrafish_atlas_and_designs.md. First split design: 5-fold manifests T1 to T4 and the table of conditions. Only two of its outputs are used later:
condition_table.csv (all later split builders) and fold 3 of T1 (it becomes design H1 in make_splits_v3.py; fold 0 is read by make_splits_v2.py).

Unit of holdout = whole conditions (knockout x stage); every embryo belongs to exactly one condition (asserted), so holding out
conditions never splits an embryo. Each manifest lists, per fold: test targets (knockout, hpf), the source for each target,
and the training conditions. Seed 20261119.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad (steps 1 and 2 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/splits/{T1,T2a,T2b,T3,T3strict,T4}.json, $DEVO_PAPER_WORK/zebrafish/splits/condition_table.csv, $DEVO_PAPER_WORK/zebrafish/splits/SPLITS.md
Usage: python pipeline/zebrafish/data_prep/make_splits.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, json, numpy as np, pandas as pd, anndata as ad
os.makedirs(f'{B}/splits', exist_ok=True)
SEED = 20261119
o = ad.read_h5ad(f'{B}/data/zscape_1925_lognorm.h5ad', backed='r').obs  # condition columns copied in by build_zscape.py
o = o.assign(ko=o['gene1+gene2'].astype(str).str.replace('+negative', '', regex=False), hpf=o['timepoint'].astype(int))
assert o.groupby('Oligo', observed=True)['condition'].nunique().max() == 1
tab = o.groupby(['ko', 'hpf'], observed=True).agg(n_cells=('ko', 'size'), n_embryos=('Oligo', 'nunique')).reset_index()
tab.to_csv(f'{B}/splits/condition_table.csv', index=False)
KO = sorted(k for k in tab.ko.unique() if k != 'control')
STAGES = sorted(tab.hpf.unique())
stages_of = {k: sorted(tab[tab.ko == k].hpf.tolist()) for k in KO}
allc = [(r.ko, int(r.hpf)) for r in tab.itertuples()]
assert len(KO) == 23 and sum(len(v) for v in stages_of.values()) == 71
rng = np.random.default_rng(SEED)
def cid(k, h): return f'{k}@{h}'
def out(name, folds, note):
    json.dump(dict(task=name, seed=SEED, note=note, folds=folds), open(f'{B}/splits/{name}.json', 'w'), indent=1)

# T1: unseen knockout x stage. Each knockout's stages go to DISTINCT folds (so >=1 stage stays in training,
# all knockouts have >=2 stages); greedy balance, largest knockouts first.
fold_sets = [[] for _ in range(5)]
order = sorted(KO, key=lambda k: (-len(stages_of[k]), rng.random()))
for k in order:
    st = list(rng.permutation(stages_of[k]))
    fs = sorted(range(5), key=lambda f: (len(fold_sets[f]), rng.random()))[:len(st)]
    for f, h in zip(fs, st):
        fold_sets[f].append((k, int(h)))
T1 = []
for f in range(5):
    test = sorted(fold_sets[f])
    for k in KO:
        assert any((k, h) not in test for h in stages_of[k])
    T1.append(dict(fold=f, test=[dict(target=cid(k, h), ko=k, hpf=h, source=cid('control', h)) for k, h in test],
                   train=[cid(k, h) for k, h in allc if (k, h) not in test]))
out('T1', T1, 'unseen knockout x stage; source = stage-matched controls; all controls in training')

# T2a: CellFlow's continuous-development case. T2b: T1 folds restricted to targets > 18 hpf, source = 18 hpf controls.
T2a = [dict(fold=0, test=[dict(target=cid('cdx4+cdx1a', 24), ko='cdx4+cdx1a', hpf=24, source=cid('control', 18))],
            train=[cid(k, h) for k, h in allc if (k, h) != ('cdx4+cdx1a', 24)])]
out('T2a', T2a, 'CellFlow 201_zebrafish_continuous: cdx4+cdx1a 24 hpf held out, source = 18 hpf controls (CellFlow used the CNS subset; '
                'we score whole embryo and CNS)')
T2b = [dict(fold=d['fold'], test=[dict(t, source=cid('control', 18)) for t in d['test'] if t['hpf'] > 18], train=d['train']) for d in T1]
out('T2b', T2b, 'T1 folds, targets > 18 hpf only, source = 18 hpf controls; Devo by rollout through intermediate stages vs direct jump')

# T3: unseen knockout, whole knockouts held out, 5 folds over 23 (5,5,5,4,4).
def t3(groups, name, note):
    gs = list(rng.permutation(len(groups)))
    fold_k = [[] for _ in range(5)]
    for g in sorted(gs, key=lambda g: -len(groups[g])):
        f = min(range(5), key=lambda f: (len(fold_k[f]), rng.random())); fold_k[f] += groups[g]
    folds = []
    for f in range(5):
        test = [(k, h) for k in sorted(fold_k[f]) for h in stages_of[k]]
        folds.append(dict(fold=f, held_out_knockouts=sorted(fold_k[f]),
                          test=[dict(target=cid(k, h), ko=k, hpf=h, source=cid('control', h)) for k, h in test],
                          train=[cid(k, h) for k, h in allc if k not in fold_k[f]]))
    assert sorted(sum([d['held_out_knockouts'] for d in folds], [])) == KO
    out(name, folds, note)
t3([[k] for k in KO], 'T3', 'unseen knockout (CellFlow-comparable: a double knockout may share a gene with a training single)')
genes_of = {k: set(k.split('+')) for k in KO}
groups = []
for k in KO:                      # union-find on shared target genes
    hit = [g for g in groups if any(genes_of[k] & genes_of[x] for x in g)]
    merged = sum(hit, []) + [k]
    groups = [g for g in groups if g not in hit] + [merged]
t3(groups, 'T3strict', f'unseen TARGET GENE: knockouts sharing a gene held out together; groups={[g for g in groups if len(g) > 1]}')

# T4: unseen stage. Fold = one stage; every condition at that stage held out, controls included.
T4 = []
for f, h in enumerate(STAGES):
    prev = [s for s in STAGES if s < h]; src = prev[-1] if prev else STAGES[1]
    T4.append(dict(fold=f, held_out_hpf=int(h), source_hpf=int(src), backward=not prev,
                   test=[dict(target=cid(k, int(h)), ko=k, hpf=int(h), source=cid('control', int(src)),
                              source_same_ko=cid(k, int(src)) if (k, src) in allc else None) for k, hh in allc if hh == h],
                   train=[cid(k, hh) for k, hh in allc if hh != h]))
out('T4', T4, 'unseen stage: all conditions (incl. controls) at one stage held out; source = previous-stage controls '
              '(18 hpf fold: no earlier stage -> source 24 hpf, BACKWARD, flagged)')
L = ['# Split manifests (generated by scripts/make_splits.py, seed %d)\n' % SEED]
for name in ['T1', 'T2a', 'T2b', 'T3', 'T3strict', 'T4']:
    d = json.load(open(f'{B}/splits/{name}.json'))
    L.append(f'## {name}\n{d["note"]}\n')
    for fd in d['folds']:
        L.append(f'- fold {fd["fold"]}: {len(fd["test"])} test targets: ' + ', '.join(t['target'] for t in fd['test']))
    L.append('')
open(f'{B}/splits/SPLITS.md', 'w').write('\n'.join(L))
print('\n'.join(L))
