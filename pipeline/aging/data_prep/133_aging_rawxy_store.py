"""Step 3 of methods/5_01_aging_atlas_registration_pairs.md: affine registration of consecutive sections and nearest-cell pairs.

For every consecutive transition of step 2 of methods/5_01_*.md: (1) the source coordinates are registered to the target section by an affine
iterative-closest-point fit in which a cell is matched only to the nearest target cell of the same cell type (10 iterations on
20,000 cells, seed 0, worst 10% of matches trimmed; started at identity and at the x-mirror, the start with the lower matched
distance wins); (2) every source cell is paired with the nearest registered target cell of the same cell type and subregion, or of
the same cell type where that subregion is absent. No expression enters. The registrations (registration.csv) are reused by
steps 4 and 5 of methods/5_01_*.md and by the scoring scripts; the pairs of this store are replaced in steps 4 and 5 of methods/5_01_*.md.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/   (steps 1 and 2 of methods/5_01_*.md)
Output  $DEVO_PAPER_WORK/aging/datasets/aging_rawxy_ctreg/{registration.csv, pairs.parquet, {train,test}_{i0,i1,s0,s1,ct0,ct1}.npy,
        {train,test}_pairs.parquet, meta.json, meta.parquet}; X, xy, neighbour tables and the basis are linked from step 1 of methods/5_01_*.md
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

SRC = os.environ.get('DEVO_AG_SRC_ROOT', f'{WORK}/datasets/aging_moscot_npy')
ROOT = os.environ.get('DEVO_AG_ROOT', f'{WORK}/datasets/aging_rawxy_ctreg')
os.makedirs(ROOT, exist_ok=True)
for f in ('X.npy', 'xy.npy', 'nbr_idx.npy', 'nbr_idx48.npy', 'latent_basis_train.npz', 'moscot_input.h5ad'):
    if not os.path.lexists(f'{ROOT}/{f}'): os.symlink(os.path.realpath(f'{SRC}/{f}'), f'{ROOT}/{f}')
meta = json.load(open(f'{SRC}/meta.json'))
M = pd.read_parquet(f'{SRC}/meta.parquet')
mouse = M.mouse_id.values; xy = M[['x', 'y']].values.astype(np.float64); ct = M.celltype.values.astype(str)
niche = M.niche.values.astype(str)
stage_ix = {s: i for i, s in enumerate(meta['stages'])}; ct_ix = {c: i for i, c in enumerate(meta['celltypes'])}
secs = pd.DataFrame(meta['sections']).T
M['patient'] = M.mouse_id.astype(str); M['si'] = [stage_ix[f"{secs.age[m]:g}"] for m in M.mouse_id]
M.to_parquet(f'{ROOT}/meta.parquet', index=False)


def nn_by_key(src_xy, a, b, key):
    """For source cells a (coords src_xy), the nearest target cell in b with the same key; -1 where none."""
    j = np.full(len(a), -1, np.int64); d = np.full(len(a), np.inf)
    for c in np.unique(key[a]):
        ma = key[a] == c; bb = b[key[b] == c]
        if len(bb) == 0: continue
        d[ma], jj = cKDTree(xy[bb]).query(src_xy[ma]); j[ma] = bb[jj]
    return j, d


def icp(a, b, init, it=10, n=20000, seed=0):
    rng = np.random.RandomState(seed); s = rng.choice(a, min(n, len(a)), replace=False)
    A = np.diag(init).astype(float); t = np.zeros(2)
    for _ in range(it):
        j, d = nn_by_key(xy[s] @ A.T + t, s, b, ct)
        keep = d < np.quantile(d, 0.9)                                     # trim the worst 10% of matches
        W, *_ = np.linalg.lstsq(np.c_[xy[s][keep], np.ones(keep.sum())], xy[j[keep]], rcond=None); A, t = W[:2].T, W[2]
    return A, t, float(np.median(nn_by_key(xy[s] @ A.T + t, s, b, ct)[1]))


P0 = pd.read_parquet(f'{SRC}/moscot_pairs.parquet')
TR = P0[P0.kind == 'consecutive'].groupby(['src', 'tgt'], sort=False).split.first().reset_index()
H = set(meta['heldout_sections'])
recs, regs = [], []
for _, r in TR.iterrows():
    s, t = r.src, r.tgt
    assert (r.split == 'test') == bool({s, t} & H)
    a = np.where(mouse == s)[0]; b = np.where(mouse == t)[0]
    A, tt, med, f = min((icp(a, b, f) + (f,) for f in [(1, 1), (-1, 1)]), key=lambda x: x[2])
    z = xy[a] @ A.T + tt
    j, d = nn_by_key(z, a, b, niche); fb = j < 0
    if fb.any(): j[fb] = nn_by_key(z[fb], a[fb], b, ct)[0]
    assert (j >= 0).all() and (ct[a] == ct[j]).all()
    recs.append(pd.DataFrame(dict(i0=a, i1=j, s0=stage_ix[f"{secs.age[s]:g}"], s1=stage_ix[f"{secs.age[t]:g}"],
                                  ct0=[ct_ix[x] for x in niche[a]], ct1=[ct_ix[x] for x in niche[j]],
                                  src=s, tgt=t, split=r.split, kind='consecutive')))
    regs.append(dict(src=s, tgt=t, split=r.split, mirror=f[0] == -1, scale=float(np.sqrt(abs(np.linalg.det(A)))),
                     shift=float(np.linalg.norm(tt)), icp_med_dist=med, A00=A[0, 0], A01=A[0, 1], A10=A[1, 0], A11=A[1, 1],
                     t0=tt[0], t1=tt[1], n=len(a), fallback=float(fb.mean()), same_niche=float((niche[a] == niche[j]).mean()),
                     uniq_tgt=len(np.unique(j)) / len(j), pair_dist=float(np.median(np.linalg.norm(z - xy[j], axis=1)))))
    print(regs[-1], flush=True)
P = pd.concat(recs, ignore_index=True); G = pd.DataFrame(regs)
G.to_csv(f'{ROOT}/registration.csv', index=False); P.to_parquet(f'{ROOT}/pairs.parquet', index=False)
for name in ('train', 'test'):
    df = P[P.split == name]
    for c in ('i0', 'i1', 's0', 's1', 'ct0', 'ct1'):
        np.save(f'{ROOT}/{name}_{c}.npy', df[c].values.astype(np.int64 if c[0] == 'i' else np.int32))
    df.to_parquet(f'{ROOT}/{name}_pairs.parquet', index=False)
tr = P[P.split == 'train']
assert not (set(tr.src) | set(tr.tgt)) & H, 'held-out section in train'
meta.update(n_train=int((P.split == 'train').sum()), n_test=int((P.split == 'test').sum()),
            split_type='heldout_atypical_sections', pairing='rawxy_ctreg_consecutive')
json.dump(meta, open(f'{ROOT}/meta.json', 'w'), indent=1)
pd.set_option('display.width', 220)
print(G[['src', 'tgt', 'split', 'mirror', 'scale', 'shift', 'fallback', 'uniq_tgt', 'pair_dist']].round(3).to_string(index=False))
print(f"train {meta['n_train']:,}  test {meta['n_test']:,}  -> {ROOT}")
