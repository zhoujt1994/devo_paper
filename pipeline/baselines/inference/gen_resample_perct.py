#!/usr/bin/env python
"""Resample floor, per-cell-type half: source cells re-drawn to the cell-type composition of the
target (step 3 of methods/2_07_baselines_copy_resample_1nn.md).

    python pipeline/baselines/inference/gen_resample_perct.py [mouse|zebrafish]
    DEVO_REP=r0 python pipeline/baselines/inference/gen_resample_perct.py mouse      # replicate draw

For each pair, 2,500 real target cells are drawn (without replacement) to fix the cell-type labels
of the rows; each row of type c is then filled with a random cell of type c from the source stage
(with replacement). A cell type that has fewer than 30 cells in the source stage is replaced by the
nearest present type, by cosine similarity of the text embedding of the cell-type names. The row
`Resample` of the benchmark uses this file for the per-cell-type metrics only; its population metrics
come from the whole-stage draw `copy_source` (compute_linear_baselines_otv4.py), because a draw that
is given the composition of the target would be an oracle for the population metrics.

Options (environment), with the values of the paper as defaults:
  POOL=full     the pool is the full source stage (atlas). POOL=zarr uses the 2,500 source cells of
                the test zarr instead and writes another tag (`resamplect`); not used in the paper.
  NCELLS=2500   number of emitted rows, the same as every other method. NCELLS=0 emits one row per
                real target cell; not used in the paper.
  DEVO_REP      "" (first draw, seed 0) or r0 | r1 | r2 (seeds 1000 | 1001 | 1002). The table averages
                the first draw, r0 and r1.

Inputs  work/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad   (source and target)
        work/embryo/datasets/GPT_embeddings_growth_factor.tsv
        <TEST_ZARR of lib/bpaths.py>/[zebrafish_]<src>_<tgt>_unknown.zarr              (must exist; read only with POOL=zarr)
Output  work/baselines/predictions/resample/pred_resamplectfulln2500_<species>[_r<k>]_<target>_unknown.npy
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from atlas_io import load_real  # noqa: E402

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
# POOL=zarr -> the 2,500 source cells of the test zarr (the pool of the copy floor)
# POOL=full -> the full real population of the source stage (also the pool of the 1-NN baseline)
POOL = os.environ.get("POOL", "full")
# NCELLS caps the number of emitted rows. Without a cap this construction emits one cell per real
# target cell (265,124 at E13.5) while every other method emits 2,500, which lowers the noise of
# its per-cell-type pseudobulks. NCELLS=2500 matches the other methods.
NCELLS = int(os.environ.get("NCELLS", "2500"))
TAG = ("resamplect" if POOL == "zarr" else "resamplectfull") + (f"n{NCELLS}" if NCELLS else "")
GF = str(bpaths.GF_EMB)
OUT = str(bpaths.pred_dir("resample"))
PAIRS = ([("E5.25", "E4.5"), ("E6.75", "E6.5"), ("E7.75", "E7.5"), ("E8.25", "E8.0"),
          ("E8.5a", "E8.25"), ("E13.5", "E12.5")] if SP == "mouse" else
         [("hpf4.8", "hpf4.3"), ("hpf7", "hpf6"), ("hpf8", "hpf7"),
          ("hpf11", "hpf10"), ("hpf12", "hpf11")])

emb = pd.read_csv(GF, sep="\t", index_col=0)
pre = f"{SP}_growth_factor_"
emb = emb[[str(i).startswith(pre) for i in emb.index]]
emb.index = [str(i).replace(pre, "").lower() for i in emb.index]
E = emb.values.astype(np.float32)
E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
conds = list(emb.index)
# Replicate draws. DEVO_REP="" is the first draw (seed 0); r0 | r1 | r2 are additional independent draws.
REP = os.environ.get("DEVO_REP", "")
assert REP in ("", "r0", "r1", "r2"), f"DEVO_REP must be ''|r0|r1|r2, got {REP!r}"
rng = np.random.default_rng({"": 0, "r0": 1000, "r1": 1001, "r2": 1002}[REP])


def nearest_present(c, present):
    if c in present:
        return c
    if c not in conds:
        return None
    v = E[conds.index(c)]
    cand = [k for k in present if k in conds]
    if not cand:
        return None
    return cand[int(np.argmax([float(v @ E[conds.index(k)]) for k in cand]))]


# The zebrafish test zarrs are named `zebrafish_<src>_<tgt>_unknown.zarr`.
ZPFX = "" if SP == "mouse" else "zebrafish_"
for tgt, src in PAIRS:
    zp = f"{bpaths.TEST_ZARR}/{ZPFX}{src}_{tgt}_unknown.zarr"
    if not os.path.exists(zp):
        print(f"  {tgt}: no test zarr, skipped"); continue
    if POOL == "zarr":
        z = zarr.open(zp, mode="r")
        Xs = np.asarray(z["video"][:, 0, :], dtype=np.float32)      # the 2,500 source cells of the test zarr
        sct = np.char.lower(np.asarray(z["real_cell_type"][:, 0], dtype=str))
    else:
        Xs, sct, _ = load_real(src, SP)                             # full population of the source stage
        Xs = np.asarray(Xs, dtype=np.float32)
        sct = np.char.lower(np.asarray(sct, dtype=str))
    Xr, ctr, _ = load_real(tgt, SP)
    ctr = np.char.lower(np.asarray(ctr, dtype=str))
    if NCELLS and NCELLS < len(ctr):
        # keep the cell-type proportions of the target, with fewer cells
        sel = rng.choice(len(ctr), size=NCELLS, replace=False)
        ctr = ctr[sel]; Xr = Xr[sel]
    out = np.zeros_like(Xr, dtype=np.float32)
    present = {c for c in np.unique(sct) if (sct == c).sum() >= 30}
    miss = 0
    for c in np.unique(ctr):
        idx = np.where(ctr == c)[0]
        use = nearest_present(c, present)
        if use is None:
            miss += len(idx); continue
        pool = np.where(sct == use)[0]
        out[idx] = Xs[rng.choice(pool, size=len(idx), replace=True)]
    o = f"{OUT}/pred_{TAG}_{SP}{'_' + REP if REP else ''}_{tgt}_unknown.npy"
    np.save(o, out)
    print(f"  {tgt}: {out.shape} from {len(Xs)} source cells "
          f"({len(present)} types present, {miss} unmatched rows) -> {os.path.basename(o)}")
