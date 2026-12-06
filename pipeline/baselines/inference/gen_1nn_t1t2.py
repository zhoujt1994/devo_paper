#!/usr/bin/env python
"""1-NN (cell retrieval), per-cell-type half, Tasks 1 and 2 (step 4 of methods/2_07_baselines_copy_resample_1nn.md).

    python pipeline/baselines/inference/gen_1nn_t1t2.py [mouse|zebrafish]

Retrieval in the space of conditions, keyed on the target. 2,500 real target cells are drawn (seed 0,
without replacement) to fix the cell-type labels of the rows. Each row of type c is filled with a
random real cell of that same type from the training stage that is nearest in time among the stages
where the type has at least 30 cells. When the type is not available (a held-out mouse cell type),
the nearest available type by cosine similarity of the text embedding of the cell-type names is used,
so that the baseline stays defined. The retrieval does not use the source cells.

The retrieval samples cells, so four draws are written: the first (generator seed 0) and three
replicates `_r0`, `_r1`, `_r2` (seeds 1000, 1001, 1002). The table averages the first, r0 and r1.

Options (environment), with the values of the paper as defaults:
  DEVO_HELDOUT_CT=1   remove the three held-out mouse cell types from the retrieval pool (mouse only;
                      zebrafish has its own cell type named `hindbrain`, which is kept).
  N_EMIT=2500         number of emitted rows. N_EMIT=0 emits one row per real target cell; not used.

Inputs  work/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad   (training stages and targets)
        work/embryo/datasets/GPT_embeddings_growth_factor.tsv
Output  work/baselines/predictions/1nn_sc/pred_1nn_sc_ct_<species>[_r<k>]_<target>_unknown.npy
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from atlas_io import load_real  # noqa: E402

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
HELDOUT = {"first heart field", "forebrain/midbrain", "hindbrain"}
HO = os.environ.get("DEVO_HELDOUT_CT", "1").strip() == "1" and SP == "mouse"
GF = str(bpaths.GF_EMB)
OUT = str(bpaths.pred_dir("1nn_sc"))
PAIRS = ([("E5.25","E4.5"),("E6.75","E6.5"),("E7.75","E7.5"),("E8.25","E8.0"),
          ("E8.5a","E8.25"),("E13.5","E12.5")] if SP == "mouse" else
         [("hpf4.8","hpf4.3"),("hpf7","hpf6"),("hpf8","hpf7"),("hpf11","hpf10"),("hpf12","hpf11")])
TRAIN = (["E3.5","E4.5","E5.5","E6.25","E6.5","E7.0","E7.25","E7.5","E8.0","E9.5","E10.5","E11.5","E12.5"]
         if SP == "mouse" else
         ["hpf3.3","hpf3.8","hpf4.3","hpf5.3","hpf6","hpf9","hpf10","hpf14","hpf18","hpf24"])
day = lambda s: float("".join(c for c in s if c.isdigit() or c == "."))

emb = pd.read_csv(GF, sep="\t", index_col=0)
pre = f"{SP}_growth_factor_"
emb = emb[[str(i).startswith(pre) for i in emb.index]]
emb.index = [str(i).replace(pre, "").lower() for i in emb.index]
E = emb.values.astype(np.float32); E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
conds = list(emb.index)
rng = np.random.default_rng(0)

# real cells per (training stage, cell type)
POOL = {}
for st in TRAIN:
    try:
        X, ct, _ = load_real(st, SP)
    except Exception:
        continue
    ct = np.char.lower(np.asarray(ct, dtype=str))
    for c in np.unique(ct):
        if (ct == c).sum() >= 30 and not (HO and c in HELDOUT):
            POOL.setdefault(c, {})[st] = X[ct == c]
print(f"{SP}: pool has {len(POOL)} cell types over {len(TRAIN)} train stages (holdout={HO})")

def nearest_ct(c):
    if c in POOL:
        return c
    if c not in conds:
        return None
    v = E[conds.index(c)]
    cand = [k for k in POOL if k in conds]
    if not cand:
        return None
    return cand[int(np.argmax([float(v @ E[conds.index(k)]) for k in cand]))]

# Number of emitted rows: 2,500, as for every other method, with the cell-type proportions of the target.
N_EMIT = int(os.environ.get("N_EMIT", "2500"))

for tgt, src in PAIRS:
    Xr, ctr, _ = load_real(tgt, SP)
    ctr = np.char.lower(np.asarray(ctr, dtype=str))
    if N_EMIT and N_EMIT < len(ctr):
        _sel = np.random.default_rng(0).choice(len(ctr), size=N_EMIT, replace=False)
        Xr, ctr = Xr[_sel], ctr[_sel]
    out = np.zeros_like(Xr, dtype=np.float32)
    td, miss = day(tgt), 0
    for c in np.unique(ctr):
        idx = np.where(ctr == c)[0]
        use = nearest_ct(c)
        if use is None:
            miss += len(idx); continue
        st = min(POOL[use], key=lambda s: abs(day(s) - td))     # nearest training stage for that cell type
        R = POOL[use][st]
        out[idx] = R[rng.choice(len(R), size=len(idx), replace=len(R) < len(idx))]
    np.save(f"{OUT}/pred_1nn_sc_ct_{SP}_{tgt}_unknown.npy", out)
    # independent replicate draws of the same retrieval
    for _r in range(3):
        _rng = np.random.default_rng(1000 + _r); o2 = np.zeros_like(out)
        for c in np.unique(ctr):
            i2 = np.where(ctr == c)[0]; u2 = nearest_ct(c)
            if u2 is None:
                continue
            s2 = min(POOL[u2], key=lambda s: abs(day(s) - td)); R2 = POOL[u2][s2]
            o2[i2] = R2[_rng.choice(len(R2), size=len(i2), replace=len(R2) < len(i2))]
        np.save(f"{OUT}/pred_1nn_sc_ct_{SP}_r{_r}_{tgt}_unknown.npy", o2)
    print(f"  {tgt}: {out.shape} over {len(np.unique(ctr))} target CTs, {miss} cells unmatched (+3 reps)")
print("DONE")
