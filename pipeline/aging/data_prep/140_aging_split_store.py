"""Step 4 of methods/5_01_aging_atlas_registration_pairs.md: store with the held-out mice of the paper (7, 57, 46, 80, 86).

Transitions: every consecutive pair along the age chain of each batch (test when it touches a held-out mouse) plus, for training,
bridges between consecutive training mice that skip held-out ones (1->11, 53->61, 75->93). Pairing as in step 3 of methods/5_01_*.md; registrations of
step 3 of methods/5_01_*.md are reused and the missing ones are fitted with the same procedure. The z-score basis of the latent encoder is computed on
the training mice of this split.

Settings used (aging_1_data.sh): DEVO_AG_HELD=7,57,46,80,86  DEVO_AG_TAG=aging_h5_fwd
Input   $DEVO_PAPER_WORK/aging/datasets/aging_rawxy_ctreg/   (step 3 of methods/5_01_*.md)
Output  $DEVO_PAPER_WORK/aging/datasets/aging_h5_fwd/{registration.csv, pairs.parquet, {train,test}_*.npy, {train,test}_pairs.parquet,
        latent_basis_train.npz, meta.json, meta.parquet}; X, xy and neighbour tables are linked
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

SRC = f'{WORK}/datasets/aging_rawxy_ctreg'
HELD = os.environ.get('DEVO_AG_HELD', '7,57,46,80,86').split(',')
TAG = os.environ.get('DEVO_AG_TAG', 'aging_h5_fwd'); ROOT = f'{WORK}/datasets/{TAG}'
os.makedirs(ROOT, exist_ok=True)
for f in ('X.npy', 'xy.npy', 'nbr_idx.npy', 'nbr_idx48.npy', 'moscot_input.h5ad'):
    if not os.path.lexists(f'{ROOT}/{f}'): os.symlink(os.path.realpath(f'{SRC}/{f}'), f'{ROOT}/{f}')
meta = json.load(open(f'{SRC}/meta.json')); M = pd.read_parquet(f'{SRC}/meta.parquet'); M.to_parquet(f'{ROOT}/meta.parquet', index=False)
mouse = M.mouse_id.astype(str).values; xy = M[['x', 'y']].values.astype(np.float64); ct = M.celltype.values.astype(str); niche = M.niche.values.astype(str)
X = np.load(f'{SRC}/X.npy', mmap_mode='r')
secs = pd.DataFrame(meta['sections']).T; stage_ix = {s: i for i, s in enumerate(meta['stages'])}; ct_ix = {c: i for i, c in enumerate(meta['celltypes'])}
REG = pd.read_csv(f'{SRC}/registration.csv'); REG['src'] = REG.src.astype(str); REG['tgt'] = REG.tgt.astype(str)


def nn_by_key(src_xy, a, b, key):
    j = np.full(len(a), -1, np.int64); d = np.full(len(a), np.inf)
    for c in np.unique(key[a]):
        ma = key[a] == c; bb = b[key[b] == c]
        if len(bb) == 0: continue
        d[ma], jj = cKDTree(xy[bb]).query(src_xy[ma]); j[ma] = bb[jj]
    return j, d


def icp(a, b, init, it=10, n=20000, seed=0):                              # as 133
    rng = np.random.RandomState(seed); s = rng.choice(a, min(n, len(a)), replace=False)
    A = np.diag(init).astype(float); t = np.zeros(2)
    for _ in range(it):
        j, d = nn_by_key(xy[s] @ A.T + t, s, b, ct); keep = d < np.quantile(d, 0.9)
        W, *_ = np.linalg.lstsq(np.c_[xy[s][keep], np.ones(keep.sum())], xy[j[keep]], rcond=None); A, t = W[:2].T, W[2]
    return A, t, float(np.median(nn_by_key(xy[s] @ A.T + t, s, b, ct)[1]))


trans = []
for b in ('A', 'B'):
    chain = list(secs[secs.batch == b].sort_values('age').index)
    trans += [(s, t, 'test' if {s, t} & set(HELD) else 'train') for s, t in zip(chain, chain[1:])]
    tr_chain = [s for s in chain if s not in HELD]
    trans += [(s, t, 'train') for s, t in zip(tr_chain, tr_chain[1:]) if (s, t, 'train') not in trans]
recs, regs = [], []
for s, t, split in trans:
    a = np.where(mouse == s)[0]; b = np.where(mouse == t)[0]; old = REG[(REG.src == s) & (REG.tgt == t)]
    if len(old): r = old.iloc[0]; A = np.array([[r.A00, r.A01], [r.A10, r.A11]]); tt = np.array([r.t0, r.t1]); src_ = 'reused'
    else: A, tt, _, _ = min((icp(a, b, f) + (f,) for f in [(1, 1), (-1, 1)]), key=lambda x: x[2]); src_ = 'fitted'
    z = xy[a] @ A.T + tt; j, d = nn_by_key(z, a, b, niche); fb = j < 0
    if fb.any(): j[fb] = nn_by_key(z[fb], a[fb], b, ct)[0]
    assert (j >= 0).all() and (ct[a] == ct[j]).all()
    recs.append(pd.DataFrame(dict(i0=a, i1=j, s0=stage_ix[f"{secs.age[s]:g}"], s1=stage_ix[f"{secs.age[t]:g}"],
                                  ct0=[ct_ix[x] for x in niche[a]], ct1=[ct_ix[x] for x in niche[j]], src=s, tgt=t, split=split, kind='consecutive')))
    regs.append(dict(src=s, tgt=t, split=split, registration=src_, A00=A[0, 0], A01=A[0, 1], A10=A[1, 0], A11=A[1, 1], t0=tt[0], t1=tt[1],
                     n=len(a), fallback=float(fb.mean()), uniq_tgt=len(np.unique(j)) / len(j), pair_dist=float(np.median(np.linalg.norm(z - xy[j], axis=1)))))
    print(f"{s}->{t} {split} ({src_} registration): n={len(a):,} median pair dist {regs[-1]['pair_dist']:.0f} um", flush=True)
P = pd.concat(recs, ignore_index=True); pd.DataFrame(regs).to_csv(f'{ROOT}/registration.csv', index=False); P.to_parquet(f'{ROOT}/pairs.parquet', index=False)
for name in ('train', 'test'):
    df = P[P.split == name]
    for c in ('i0', 'i1', 's0', 's1', 'ct0', 'ct1'): np.save(f'{ROOT}/{name}_{c}.npy', df[c].values.astype(np.int64 if c[0] == 'i' else np.int32))
    df.to_parquet(f'{ROOT}/{name}_pairs.parquet', index=False)
trp = P[P.split == 'train']; assert not (set(trp.src) | set(trp.tgt)) & set(HELD), 'held-out section in train'
idx = np.where(~np.isin(mouse, HELD))[0]; mu = np.zeros(X.shape[1]); sq = np.zeros(X.shape[1])   # latent basis, training mice only
for s in range(0, len(idx), 100000):
    bb = np.asarray(X[idx[s:s + 100000]], dtype=np.float64); mu += bb.sum(0); sq += (bb ** 2).sum(0)
mu /= len(idx); sd = np.sqrt(np.maximum(sq / len(idx) - mu ** 2, 0)).clip(min=1e-2)
np.savez(f'{ROOT}/latent_basis_train.npz', mean=mu.astype(np.float32), sd=sd.astype(np.float32))
meta.update(heldout_sections=HELD, n_train=int(len(trp)), n_test=int((P.split == 'test').sum()), split_type='heldout_' + '_'.join(HELD),
            pairing='rawxy_ctreg_consecutive')
json.dump(meta, open(f'{ROOT}/meta.json', 'w'), indent=1)
print(f"train {meta['n_train']:,} ({trp.groupby(['src', 'tgt']).ngroups} transitions)  test {meta['n_test']:,}  held {HELD} -> {ROOT}")
