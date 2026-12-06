"""Step 4 of methods/6_03_lung_maps_pairing_weight_niche_embedding.md: the held-out patient P3 paired again with other weights of the spatial term (alpha sweep).

The subsample of step 3 of methods/6_01_*.md is reproduced by replaying its random stream through the patient loop (the script asserts that the
subsample covers the source spots of the original pairs). For every alpha on the command line, moscot is solved with the settings
of step 3 of methods/6_01_*.md (epsilon 0.01, same marginals): SpatioTemporalProblem for alpha > 0, TemporalProblem (expression cost only) for alpha = 0.
Needs a GPU and the moscot environment.

Command  python repair_p3.py 0.5 0.0 0.25 0.9
Input    $DEVO_PAPER_WORK/lung/datasets/lung_moscot/{lung_moscot_clean.h5ad, moscot_all_pairs.parquet} (step 3 of methods/6_01_*.md)
Output   $DEVO_PAPER_WORK/lung/tables/alpha_sweep/pairs_P3_alpha{0.5,0.0,0.25,0.9}.parquet
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cuda'); os.environ.setdefault('CUDA_VISIBLE_DEVICES', '4')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false'); os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.25')
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import json, warnings, time
import numpy as np, pandas as pd, anndata as ad
warnings.filterwarnings('ignore'); t0 = time.time(); log = lambda m: print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
OUT = os.path.join(WORK, 'tables', 'alpha_sweep'); os.makedirs(OUT, exist_ok=True); D = os.path.join(WORK, 'datasets/lung_moscot')
A = ad.read_h5ad(f'{D}/lung_moscot_clean.h5ad')
ORD = list(A.obs.stage.cat.categories) if hasattr(A.obs.stage, 'cat') else json.load(open(os.path.join(WORK, 'datasets/lung_npy/meta.json')))['stages']
rng = np.random.RandomState(0); pats = sorted(A.obs.patient.unique()); TARGET = 'P3'
for pat in pats:                                                  # replay the rng exactly as the original loop
    gi_all = np.where((A.obs.patient == pat).values)[0]; sub = A.obs.iloc[gi_all]
    stages = [s for s in ORD if (sub.stage == s).sum() >= 200]
    if len(stages) < 2: continue
    loc = [rng.choice(np.where((sub.stage == s).values)[0], min(8000, (sub.stage == s).sum()), replace=False) for s in stages]
    if pat == TARGET: loc = np.sort(np.concatenate(loc)); gi = gi_all[loc]; break
orig = pd.read_parquet(f'{D}/moscot_all_pairs.parquet'); orig = orig[orig.patient == TARGET]
assert set(orig.i0) <= set(gi), 'subsample replay does not cover the original source spots'
log(f'{TARGET}: stages {stages}, subsample {len(gi)} spots, original source spots reproduced')
B = A[gi].copy(); B.obs['t'] = pd.Categorical(B.obs.stage.map({s: i for i, s in enumerate(stages)}).astype(int))
from moscot.problems.spatiotemporal import SpatioTemporalProblem
from moscot.problems.time import TemporalProblem
for alpha in [float(a) for a in sys.argv[1:]] or [0.5, 0.0]:
    if alpha > 0:
        p = SpatioTemporalProblem(B).score_genes_for_marginals(gene_set_proliferation='human', gene_set_apoptosis='human')
        p = p.prepare(time_key='t', spatial_key='spatial', joint_attr='X_pca').solve(alpha=alpha, epsilon=0.01); kind = 'SpatioTemporalProblem'
    else:                                                         # alpha = 0: expression cost only, same marginals and epsilon
        p = TemporalProblem(B).score_genes_for_marginals(gene_set_proliferation='human', gene_set_apoptosis='human')
        p = p.prepare(time_key='t', joint_attr='X_pca').solve(epsilon=0.01); kind = 'TemporalProblem'
    rec = []
    for (st, tt), pr in p.problems.items():
        T = np.asarray(pr.solution.transport_matrix); si = np.where((B.obs.t == st).values)[0]; ti = np.where((B.obs.t == tt).values)[0]
        j = (T / (T.sum(1, keepdims=True) + 1e-300)).argmax(1)
        rec.append(pd.DataFrame(dict(i0=gi[si], i1=gi[ti][j], transition=f'{stages[st]}->{stages[tt]}')))
    R = pd.concat(rec, ignore_index=True); R.to_parquet(f'{OUT}/pairs_{TARGET}_alpha{alpha}.parquet', index=False)
    m = R.merge(orig[['i0', 'i1']], on='i0', suffixes=('', '_orig'))
    log(f'alpha={alpha} ({kind}): {len(R)} pairs; same target as the original pairing for {(m.i1 == m.i1_orig).mean():.3f} of source spots')
