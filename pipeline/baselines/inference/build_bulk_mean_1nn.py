#!/usr/bin/env python
"""Mean (bulk) and 1-NN (bulk) baselines of Tasks 1 and 2 (step 6 of methods/2_07_baselines_copy_resample_1nn.md).

    python pipeline/baselines/inference/build_bulk_mean_1nn.py [mouse|zebrafish]

Definitions:
  mean_bulk_ct   per cell type: the mean over the training stages of the pseudobulk of that cell type.
  mean_bulk_pop  the mean over the training stages of the pooled pseudobulk.
  1nn_bulk_ct    per cell type: the pseudobulk of the nearest training condition (stage x cell type),
                 nearest in time among the stages where that type has at least 30 cells. For a target
                 cell type that no training stage supplies (a held-out type), the pseudobulk of the
                 nearest available type by cosine similarity of the text embedding of the cell-type
                 names is used. This substitution is made for 1-NN only, not for the mean.
  1nn_bulk_pop   the pooled pseudobulk at the nearest training stage.

The pool is the full atlas of each training stage with the held-out cell types removed. The atlas
matrix is already log-normalised; no transform is applied. The predictions do not depend on the
source cells, so they are written as bulk objects and scored against real pseudobulk by the bulk
scorer (score_bulk_baselines.py), never through the per-cell scorer:

    pred_<tag>_ct_<tgt>.npz    profiles (K x G) + cell_types (K,)   one row per cell type
    pred_<tag>_pop_<tgt>.npy   one (G,) vector

Option (environment), with the value of the paper as default:
  DEVO_HELDOUT_CT=1   remove the three held-out mouse cell types (mouse only; file names carry `_hoct`).

Inputs  work/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad   (training stages and targets)
        work/embryo/datasets/GPT_embeddings_growth_factor.tsv
Outputs work/baselines/predictions/mean_bulk/pred_mean_bulk_{ct,pop}{_hoct|_zebra}_<tgt>_unknown.{npz,npy}
        work/baselines/predictions/1nn_bulk/pred_1nn_bulk_{ct,pop}{_hoct|_zebra}_<tgt>_unknown.{npz,npy}
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from atlas_io import load_real  # noqa: E402

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
HO = os.environ.get("DEVO_HELDOUT_CT", "1") == "1"
HELDOUT = {"first heart field", "forebrain/midbrain", "hindbrain"} if (HO and SP == "mouse") else set()
HSFX = "_hoct" if HO and SP == "mouse" else ""
SFX = "" if SP == "mouse" else "_zebra"
OUT = {"mean_bulk": str(bpaths.pred_dir("mean_bulk")), "1nn_bulk": str(bpaths.pred_dir("1nn_bulk"))}

# The pool is the full atlas of each stage, held-out cell types removed. load_real returns the
# log-normalised matrix; no transform is applied here.
MIN_CELLS = 30            # the same threshold as the scorer of Tasks 1 and 2
if SP == "mouse":
    PAIRS = [("E5.25", "E4.5"), ("E6.75", "E6.5"), ("E7.75", "E7.5"),
             ("E8.25", "E8.0"), ("E8.5a", "E8.25"), ("E13.5", "E12.5")]
    TRAIN = ["E3.5", "E4.5", "E5.5", "E6.25", "E6.5", "E7.0", "E7.25", "E7.5",
             "E8.0", "E9.5", "E10.5", "E11.5", "E12.5"]
else:
    PAIRS = [("hpf4.8", "hpf4.3"), ("hpf7", "hpf6"), ("hpf8", "hpf7"),
             ("hpf11", "hpf10"), ("hpf12", "hpf11")]
    TRAIN = ["hpf3.3", "hpf3.8", "hpf4.3", "hpf5.3", "hpf6", "hpf9", "hpf10",
             "hpf14", "hpf18", "hpf24"]

day = lambda s: float("".join(c for c in str(s) if c.isdigit() or c == "."))

# Fallback for a held-out cell type: the nearest remaining cell type by cosine similarity of the
# text embedding, the same rule as gen_1nn_t1t2.nearest_ct, so that the bulk form and the
# cell-retrieval form of 1-NN substitute identically.
_GF = str(bpaths.GF_EMB)
_emb = pd.read_csv(_GF, sep="\t", index_col=0)
_pre = f"{SP}_growth_factor_"
_emb = _emb[[str(i).startswith(_pre) for i in _emb.index]]
_emb.index = [str(i).replace(_pre, "").lower() for i in _emb.index]
_E = _emb.values.astype(np.float32); _E /= (np.linalg.norm(_E, axis=1, keepdims=True) + 1e-8)
_conds = list(_emb.index)


def nearest_ct(c, pool):
    """The type itself if present, else the nearest available type by embedding cosine."""
    if c in pool:
        return c
    if c not in _conds:
        return None
    v = _E[_conds.index(c)]
    cand = [k for k in pool if k in _conds]
    if not cand:
        return None
    return cand[int(np.argmax([float(v @ _E[_conds.index(k)]) for k in cand]))]
def norm_stage(x):
    """Same convention as compute_mean_knn_baselines.py -- the zarr stores 'embryonic day 7.25'
    while the test zarrs are named 'E7.25', and E8.5 is E8.5a."""
    x = str(x).replace("hours postfertilization ", "hpf").replace("embryonic day ", "E").strip()
    return {"E7": "E7.0", "E8": "E8.0", "E8.5": "E8.5a"}.get(x, x)


def main():
    print(f"{SP}: {len(TRAIN)} train stages, targets {[t for t, _ in PAIRS]}", flush=True)
    pb_ct, pb_pop = {}, {}
    for st in TRAIN:
        X, ct, _ = load_real(st, SP)
        X = np.asarray(X, dtype=np.float32)          # already log-normalised; no second transform
        ct = np.char.lower(np.asarray(ct, dtype=str))
        ok = ~np.isin(ct, list(HELDOUT))
        if not ok.any():
            continue
        pb_pop[st] = X[ok].mean(0)
        pb_ct[st] = {c: X[(ct == c) & ok].mean(0) for c in np.unique(ct[ok])
                     if ((ct == c) & ok).sum() >= MIN_CELLS}
        print(f"  {st}: {int(ok.sum())} cells -> {len(pb_ct[st])} CTs with >= {MIN_CELLS}", flush=True)
    tr = [s_ for s_ in pb_pop]
    allc = set().union(*[set(pb_ct[s_]) for s_ in tr]) if tr else set()

    n = 0
    for tgt, _src in PAIRS:
        td = day(tgt)
        G = len(pb_pop[tr[0]])

        m_pop = np.mean([pb_pop[s] for s in tr], 0)
        m_ct = {c: np.mean([pb_ct[s][c] for s in tr if c in pb_ct[s]], 0)
                for c in allc if any(c in pb_ct[s] for s in tr)}
        near_t = min(tr, key=lambda s: abs(day(s) - td))
        n_pop = pb_pop[near_t]
        n_ct = {}
        for c in allc:
            have = [s for s in tr if c in pb_ct[s]]
            if have:
                n_ct[c] = pb_ct[min(have, key=lambda s: abs(day(s) - td))][c]
        # SUBSTITUTE for the target's cell types that training never supplies (the held-out ones).
        # Indexed by the type the metric ASKS about, carrying the nearest known type's pseudobulk --
        # exactly what the cell-retrieval half emits for those cells.
        _tX, _tct, _ = load_real(tgt, SP)
        _tgt_types = {c for c in np.unique(np.asarray(_tct, dtype=str))
                      if (np.asarray(_tct, dtype=str) == c).sum() >= MIN_CELLS}
        _sub = 0
        for c in sorted(_tgt_types - set(allc)):
            u = nearest_ct(c, allc)
            if u is None:
                continue
            # 1-NN only. Substituting the nearest known condition is what 1-NN means. Mean (bulk) is
            # the average over the training stages of this cell type; when the type was never in
            # training there is nothing to average, so a held-out type has a 1-NN bulk value and no
            # Mean bulk value.
            if u in n_ct:
                n_ct[c] = n_ct[u]
                _sub += 1
        if _sub:
            print(f"  {tgt}: substituted {_sub} target cell type(s) absent from training", flush=True)

        def emit(per_ct, pop, tag):
            # the TARGET's cell types are the right index -- what the metric asks about -- not the
            # source's, and not whatever happened to be tiled.
            cts = sorted(per_ct)
            P = np.stack([per_ct[c] for c in cts], 0).astype(np.float32) if cts else np.zeros((0, G))
            np.savez(f"{OUT[tag]}/pred_{tag}_ct{SFX}{HSFX}_{tgt}_unknown.npz",
                     profiles=P, cell_types=np.array(cts, dtype=object))
            np.save(f"{OUT[tag]}/pred_{tag}_pop{SFX}{HSFX}_{tgt}_unknown.npy", pop.astype(np.float32))

        emit(m_ct, m_pop, "mean_bulk")
        emit(n_ct, n_pop, "1nn_bulk")
        n += 1
        print(f"  {tgt}: nearest={near_t} CTs mean={len(m_ct)} nn={len(n_ct)} (bulk profiles)", flush=True)
    print(f"DONE {SP}: {n} targets -> mean_bulk_{{ct,pop}} / 1nn_bulk_{{ct,pop}}")


if __name__ == "__main__":
    main()
