"""Step 2 of methods/5_01_aging_atlas_registration_pairs.md: list of section-to-section transitions (and moscot pairs) of the aging atlas.

Transitions run between consecutive ages within a batch (A and B are two parallel series), plus first to last of each series. Each
transition is solved as a two-section moscot SpatioTemporalProblem (expression PCA and within-section coordinates, balanced
marginals) on subsamples of at most MAXN cells per section, ROUNDS disjoint subsamples. Step 3 of methods/5_01_*.md reads from the output only the list
of consecutive transitions (columns src, tgt, split, kind); the moscot cell pairs themselves are not used by the models of the paper.
Needs a GPU and the moscot environment (JAX).

Settings used (aging_1_data.sh): DEVO_MOSCOT_MAXN=8000, DEVO_MOSCOT_ROUNDS=11, alpha 0.5, epsilon 0.01.
Input   $DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/{meta.json, moscot_input.h5ad}   (step 1 of methods/5_01_*.md)
Output  $DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/{moscot_pairs.parquet, moscot_diag.csv}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os
os.environ.setdefault('JAX_PLATFORMS', 'cuda')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('DEVO_MOSCOT_GPU', '2'))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.25')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
import json, time, warnings
import numpy as np, pandas as pd, anndata as ad
warnings.filterwarnings('ignore')
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

ROOT = os.environ.get('DEVO_AG_ROOT', f'{WORK}/datasets/aging_moscot_npy')
MAXN = int(os.environ.get('DEVO_MOSCOT_MAXN', '8000'))
ALPHA = float(os.environ.get('DEVO_MOSCOT_ALPHA', '0.5'))
EPS = float(os.environ.get('DEVO_MOSCOT_EPS', '0.01'))
ROUNDS = int(os.environ.get('DEVO_MOSCOT_ROUNDS', '3'))
# DEVO_MOSCOT_SAMECT=1: each source cell is paired to the target cell of the SAME celltype that carries the most
# coupling mass in its row (the OT-closest same-type cell); sources with no same-type target in the subsample drop.
SAMECT = os.environ.get('DEVO_MOSCOT_SAMECT', '0') == '1'
meta = json.load(open(f'{ROOT}/meta.json'))
H = set(meta['heldout_sections'])
secs = pd.DataFrame(meta['sections']).T.sort_values('age')


def transitions():
    out = []
    for b in ('A', 'B'):
        full = secs.index[secs.batch == b].tolist()
        tr = [m for m in full if m not in H]
        out += [(s, t, 'train', 'consecutive') for s, t in zip(tr[:-1], tr[1:])]
        out.append((tr[0], tr[-1], 'train', 'first_last'))
        out += [(s, t, 'test', 'consecutive') for s, t in zip(full[:-1], full[1:]) if s in H or t in H]
        if full[-1] in H or full[0] in H:
            out.append((full[0], full[-1], 'test', 'first_last'))
    return out


TR = transitions()
for s, t, sp, kind in TR:
    log(f"{sp:5s} {kind:11s} {s}({secs.age[s]}) -> {t}({secs.age[t]})  batch {secs.batch[s]}")
assert not any(sp == 'train' and (s in H or t in H) for s, t, sp, _ in TR)

A = ad.read_h5ad(f'{ROOT}/moscot_input.h5ad')
mouse = A.obs.mouse_id.values
stage_ix = {s: i for i, s in enumerate(meta['stages'])}
ct_ix = {c: i for i, c in enumerate(meta['celltypes'])}
niche = A.obs.niche.values
log(f"{A.shape}  alpha={ALPHA} eps={EPS} maxN={MAXN} rounds={ROUNDS}")

from moscot.problems.spatiotemporal import SpatioTemporalProblem
rng = np.random.RandomState(0)
recs, diag = [], []
for s, t, sp, kind in TR:
    gs, gt = np.where(mouse == s)[0], np.where(mouse == t)[0]
    ps, pt = rng.permutation(gs), rng.permutation(gt)
    for r in range(ROUNDS):
        si_g = np.sort(ps[r * MAXN:(r + 1) * MAXN])
        # disjoint target chunk while the target section has cells left, else a fresh random draw
        ti_g = np.sort(pt[r * MAXN:(r + 1) * MAXN]) if (r + 1) * MAXN <= len(pt) else \
            np.sort(rng.choice(gt, min(MAXN, len(gt)), replace=False))
        if len(si_g) < 500:
            break
        gi = np.concatenate([si_g, ti_g])
        B = A[gi].copy()
        B.obs['t'] = pd.Categorical(np.r_[np.zeros(len(si_g), int), np.ones(len(ti_g), int)])
        try:
            stp = SpatioTemporalProblem(B).prepare(time_key='t', spatial_key='spatial', joint_attr='X_pca')
            stp = stp.solve(alpha=ALPHA, epsilon=EPS)
        except Exception as e:
            log(f"  {s}->{t} r{r}: FAILED {type(e).__name__}: {str(e)[:200]}"); continue
        T = np.asarray(stp.problems[(0, 1)].solution.transport_matrix)
        if SAMECT:
            cts = np.asarray(A.obs.celltype.values, dtype=str)
            same = cts[si_g][:, None] == cts[ti_g][None, :]
            keep = same.any(1)
            j = np.where(same, T, -np.inf).argmax(1)[keep]
            si_g = si_g[keep]
        else:
            j = T.argmax(1)
        conv = bool(stp.problems[(0, 1)].solution.converged)
        recs.append(pd.DataFrame(dict(
            i0=si_g, i1=ti_g[j],
            s0=stage_ix[f"{secs.age[s]:g}"], s1=stage_ix[f"{secs.age[t]:g}"],
            ct0=[ct_ix[c] for c in niche[si_g]], ct1=[ct_ix[c] for c in niche[ti_g[j]]],
            src=s, tgt=t, split=sp, kind=kind, round=r)))
        same_ct = float((A.obs.celltype.values[si_g] == A.obs.celltype.values[ti_g[j]]).mean())
        same_sr = float((A.obs.subregion.values[si_g] == A.obs.subregion.values[ti_g[j]]).mean())
        u = float(len(np.unique(j)) / len(ti_g))
        diag.append(dict(src=s, tgt=t, split=sp, kind=kind, round=r, n_src=len(si_g), n_tgt=len(ti_g),
                         converged=conv, uniq_tgt_frac=u, same_celltype=same_ct, same_subregion=same_sr))
        log(f"  {sp} {s}->{t} r{r}: {len(si_g):,} src conv={conv} uniqTgt={u:.3f} "
            f"sameCT={same_ct:.3f} sameSubregion={same_sr:.3f}")

P = pd.concat(recs, ignore_index=True)
P.to_parquet(f'{ROOT}/moscot_pairs.parquet', index=False)
pd.DataFrame(diag).to_csv(f'{ROOT}/moscot_diag.csv', index=False)
log(f"TOTAL {len(P):,} pairs; " + str(P.groupby('split').size().to_dict()))
print(P.groupby(['split', 'kind', 'src', 'tgt']).size().to_string(), flush=True)
print(f"=== DONE -> {ROOT}/moscot_pairs.parquet ===", flush=True)
