"""Step 3 of methods/6_01_lung_dataset_pairs_training_prediction.md: optimal-transport pairs between lesions of the same patient (moscot).

For every patient with at least two stages of at least 200 spots: at most 8,000 spots per stage are drawn (one numpy stream,
seed 0, patients in sorted order), a moscot SpatioTemporalProblem is prepared on the PCA (joint_attr X_pca) and the spot
coordinates, with marginals from the moscot proliferation and apoptosis gene sets (score_genes_for_marginals, human), and solved
with alpha = 0.5 and epsilon = 0.01. Every source spot is paired with the target spot of the largest coupling mass in its row.
Needs a GPU and the moscot environment (JAX).

The script reads `lung_moscot_clean.h5ad` (DEVO_MOSCOT_H5AD). Step 2 of methods/6_01_*.md writes `lung_moscot.h5ad`; the script that made the `clean`
file from it is not in this repository (see the Notes of methods/6_01_lung_dataset_pairs_training_prediction.md).
Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot/lung_moscot_clean.h5ad
Output  $DEVO_PAPER_WORK/lung/datasets/lung_moscot/{moscot_all_pairs.parquet, moscot_all_diag.csv}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os
os.environ.setdefault('JAX_PLATFORMS', os.environ.get('DEVO_MOSCOT_JAX', 'cuda'))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('DEVO_MOSCOT_GPU', '4'))
# shared machine: never let JAX grab 75% of the card
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.25')
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
import json, time, warnings
import numpy as np, pandas as pd, anndata as ad
warnings.filterwarnings('ignore')
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

OUT = os.environ.get('DEVO_MOSCOT_OUT', f'{WORK}/datasets/lung_moscot')
MAXN = int(os.environ.get('DEVO_MOSCOT_MAXN', '8000'))
ALPHA = float(os.environ.get('DEVO_MOSCOT_ALPHA', '0.5'))
EPS = float(os.environ.get('DEVO_MOSCOT_EPS', '0.01'))
DRAWS = int(os.environ.get('DEVO_MOSCOT_DRAWS', '1'))
rng = np.random.RandomState(0)

A = ad.read_h5ad(f"{OUT}/{os.environ.get('DEVO_MOSCOT_H5AD','lung_moscot_clean.h5ad')}")
ORD = list(A.obs.stage.cat.categories) if hasattr(A.obs.stage, 'cat') else \
      json.load(open(f'{WORK}/datasets/lung_npy/meta.json'))['stages']
CTS = sorted(A.obs.celltype.unique())
ct2i = {c: i for i, c in enumerate(CTS)}
pats = sorted(A.obs.patient.unique())
log(f"{A.shape}  {len(pats)} patients  alpha={ALPHA} eps={EPS} maxN={MAXN} draws={DRAWS}")

from moscot.problems.spatiotemporal import SpatioTemporalProblem

recs, diag = [], []
for pat in pats:
    gi_all = np.where((A.obs.patient == pat).values)[0]        # global row indices
    sub = A[gi_all]
    stages = [s for s in ORD if (sub.obs.stage == s).sum() >= 200]
    if len(stages) < 2:
        log(f"{pat}: {stages} -> skip"); continue
    loc = []
    for s in stages:
        i = np.where((sub.obs.stage == s).values)[0]
        loc.append(rng.choice(i, min(MAXN, len(i)), replace=False))
    loc = np.sort(np.concatenate(loc))
    gi = gi_all[loc]                                            # global idx of the subsample
    B = sub[loc].copy()
    B.obs['t'] = pd.Categorical(B.obs.stage.map({s: i for i, s in enumerate(stages)}).astype(int))
    try:
        stp = SpatioTemporalProblem(B)
        stp = stp.score_genes_for_marginals(gene_set_proliferation='human',
                                            gene_set_apoptosis='human')
        stp = stp.prepare(time_key='t', spatial_key='spatial', joint_attr='X_pca')
        stp = stp.solve(alpha=ALPHA, epsilon=EPS)
    except Exception as e:
        log(f"{pat}: FAILED {type(e).__name__}: {str(e)[:150]}"); continue

    for k in stp.problems:
        st, tt = k
        T = np.asarray(stp.problems[k].solution.transport_matrix)
        si = np.where((B.obs.t == st).values)[0]
        ti = np.where((B.obs.t == tt).values)[0]
        rs = T / (T.sum(1, keepdims=True) + 1e-300)
        picks = ([rs.argmax(1)] if DRAWS == 1 else
                 [np.array([rng.choice(len(ti), p=rs[r]) for r in range(len(si))])
                  for _ in range(DRAWS)])
        for j in picks:
            recs.append(pd.DataFrame(dict(
                i0=gi[si], i1=gi[ti][j],
                s0=ORD.index(stages[st]), s1=ORD.index(stages[tt]),
                ct0=[ct2i[c] for c in B.obs.celltype.values[si]],
                ct1=[ct2i[c] for c in B.obs.celltype.values[ti][j]],
                patient=pat, transition=f"{stages[st]}->{stages[tt]}")))
        u = float(len(np.unique(picks[0])) / len(ti))
        diag.append(dict(patient=pat, transition=f"{stages[st]}->{stages[tt]}",
                         n_src=len(si), n_tgt=len(ti), uniq_tgt_frac=u))
        log(f"  {pat} {stages[st]}->{stages[tt]}: {len(si):,} src, uniqTgt={u:.3f}")

P = pd.concat(recs, ignore_index=True)
P.to_parquet(f'{OUT}/moscot_all_pairs.parquet', index=False)
pd.DataFrame(diag).to_csv(f'{OUT}/moscot_all_diag.csv', index=False)
log(f"TOTAL {len(P):,} pairs over {P.patient.nunique()} patients, "
    f"{P.transition.nunique()} distinct transitions")
print(P.groupby('transition').size().to_string(), flush=True)
print(f"=== DONE -> {OUT}/moscot_all_pairs.parquet ===", flush=True)
