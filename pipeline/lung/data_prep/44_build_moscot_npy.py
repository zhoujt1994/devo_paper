"""Step 4 of methods/6_01_lung_dataset_pairs_training_prediction.md: the paired store that training, inference and scoring read.

The pairs of step 3 of methods/6_01_*.md are split by patient (held out: P1, P3, P10, from meta.json of step 1 of methods/6_01_*.md) into train_* and test_* index tables.
X.npy, nbr_idx.npy, xy.npy and meta.parquet are linked from step 1 of methods/6_01_*.md (same row order). The random test pairs of step 1 of methods/6_01_*.md are copied
as test_rand_* (not used by the paper).

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot/moscot_all_pairs.parquet (step 3 of methods/6_01_*.md), datasets/lung_npy/ (step 1 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/{train,test,test_rand}_{i0,i1,s0,s1,ct0,ct1}.npy, meta.json, links
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, json, shutil
import numpy as np, pandas as pd

OUT = os.environ.get('DEVO_MOSCOT_OUT', f'{WORK}/datasets/lung_moscot')
SRC = os.environ.get('DEVO_LU_SRC', f'{WORK}/datasets/lung_npy')
DST = os.environ.get('DEVO_MOSCOT_NPY_OUT', f'{WORK}/datasets/lung_moscot_npy')
TEST = os.environ.get('DEVO_LU_TEST', '').split(',') if os.environ.get('DEVO_LU_TEST') else None
os.makedirs(DST, exist_ok=True)

src_meta = json.load(open(f'{SRC}/meta.json'))
TEST = TEST or src_meta['test_patients']
P = pd.read_parquet(f'{OUT}/moscot_all_pairs.parquet')
print(f"moscot pairs: {len(P):,} over {P.patient.nunique()} patients")

# reuse the heavy arrays by symlink -- identical row indexing
for f in ['X.npy', 'nbr_idx.npy', 'xy.npy', 'meta.parquet']:
    d = f'{DST}/{f}'
    if os.path.islink(d) or os.path.exists(d):
        os.remove(d)
    os.symlink(f'{SRC}/{f}', d)

is_test = P.patient.isin(TEST).values
counts = {}
for tag, m in [('train', ~is_test), ('test', is_test)]:
    d = P[m]
    np.save(f'{DST}/{tag}_i0.npy', d.i0.values.astype(np.int32))
    np.save(f'{DST}/{tag}_i1.npy', d.i1.values.astype(np.int32))
    np.save(f'{DST}/{tag}_s0.npy', d.s0.values.astype(np.int8))
    np.save(f'{DST}/{tag}_s1.npy', d.s1.values.astype(np.int8))
    np.save(f'{DST}/{tag}_ct0.npy', d.ct0.values.astype(np.int16))
    np.save(f'{DST}/{tag}_ct1.npy', d.ct1.values.astype(np.int16))
    counts[tag] = len(d)
    print(f"  {tag}: {len(d):,} pairs, patients {sorted(d.patient.unique())}")

# keep the ORIGINAL random-paired test set alongside, for the comparable number
for f in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']:
    shutil.copy(f'{SRC}/test_{f}.npy', f'{DST}/test_rand_{f}.npy')
n_rand = len(np.load(f'{DST}/test_rand_i0.npy'))
print(f"  test_rand: {n_rand:,} pairs (original lineage-constrained random)")

meta = dict(src_meta)
meta.update({'n_train': counts['train'], 'n_test': counts['test'],
             'n_test_rand': n_rand, 'test_patients': TEST,
             'train_patients': sorted(set(P.patient.unique()) - set(TEST)),
             'pairing': 'moscot SpatioTemporalProblem OT coupling, within patient, '
                        'alpha=0.5 eps=0.01, unbalanced marginals from moscot '
                        'proliferation/apoptosis gene-set scores (scored on the 1500-HVG panel)',
             'reuses': f'X.npy/nbr_idx.npy/xy.npy/meta.parquet symlinked from {SRC}',
             'eval_note': 'test_* = moscot-paired; test_rand_* = original random pairs. '
                          'On random pairs the Mean(stage x ct) baseline is Bayes optimal.'})
json.dump(meta, open(f'{DST}/meta.json', 'w'), indent=2)
print(f"\ngene_size={meta['gene_size']} k_nbr={meta['k_nbr']} spatial_dim={meta['spatial_dim']}")
print(f"=== DONE -> {DST} ===")
