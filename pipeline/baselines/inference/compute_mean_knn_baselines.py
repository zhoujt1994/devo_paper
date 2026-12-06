#!/usr/bin/env python
"""1-NN (cell retrieval), population half, Tasks 1 and 2 (step 4 of methods/2_07_baselines_copy_resample_1nn.md).

    python pipeline/baselines/inference/compute_mean_knn_baselines.py [mouse|zebrafish]
    DEVO_REP=r0 python pipeline/baselines/inference/compute_mean_knn_baselines.py mouse     # replicate draw

2,500 real cells drawn from the training stage that is nearest in time to the target, cell type
ignored (without replacement when the stage has at least 2,500 cells). The row `1-NN (cell retrieval)`
of the benchmark uses this file for the population metrics only (population delta and log fold change,
composition correlation, cell-type coverage); its per-cell-type metrics come from gen_1nn_t1t2.py.
The atlas matrix is already log-normalised; no transform is applied here.

Options (environment), with the values of the paper as defaults:
  DEVO_HELDOUT_CT=1   remove the three held-out mouse cell types from the pool (mouse only). The first
                      draw of the paper was made with this value. The replicate draws r0, r1, r2 of mouse
                      that the paper used were made with DEVO_HELDOUT_CT=0 (their pools contain the
                      held-out cell types); make_baselines.sh calls the script in that way.
  DEVO_REP            "" (first draw, seed 0) or r0 | r1 | r2 (seeds 1000 | 1001 | 1002).

Input   work/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad   (training stages)
Output  work/baselines/predictions/1nn_sc/pred_1nn_sc_pop_<species>[_r<k>]_<target>_unknown.npy
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from atlas_io import load_real  # noqa: E402

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
OUT = str(bpaths.pred_dir("1nn_sc"))
N = 2500
# Replicate draws: the same seed ladder as gen_resample_perct.py.
REP = os.environ.get("DEVO_REP", "")
assert REP in ("", "r0", "r1", "r2"), f"DEVO_REP must be ''|r0|r1|r2, got {REP!r}"
rng = np.random.default_rng({"": 0, "r0": 1000, "r1": 1001, "r2": 1002}[REP])

# Cell-type holdout. This baseline samples real training cells, so without a filter it can emit a
# held-out cell type that the Devo models never saw as a target. Mouse only: the list is a mouse
# vocabulary and zebrafish has its own cell type named `hindbrain`, which must not be removed.
HELDOUT = {"first heart field", "forebrain/midbrain", "hindbrain"}
HO = os.environ.get("DEVO_HELDOUT_CT", "1").strip() == "1" and SP == "mouse"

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


def day(stage):
    import re
    return float(re.sub(r"[^0-9.]", "", stage))


def main():
    print(f"{SP}: holdout={'ON' if HO else 'off'}  train stages {TRAIN}", flush=True)
    cache = {}

    def pool(stage):
        """The full real population at `stage`, held-out cell types removed. Cached: several
        targets share a nearest training stage."""
        if stage not in cache:
            X, ct, _ = load_real(stage, SP)
            X = np.asarray(X, dtype=np.float32)      # already log-normalised; no second transform
            ct = np.char.lower(np.asarray(ct, dtype=str))
            keep = ~np.isin(ct, list(HELDOUT)) if HO else np.ones(len(ct), bool)
            cache[stage] = X[keep]
            print(f"  pool {stage}: {len(X)} cells -> {int(keep.sum())} after holdout", flush=True)
        return cache[stage]

    for tgt, _src in PAIRS:
        td = day(tgt)
        near = min(TRAIN, key=lambda s: abs(day(s) - td))          # nearest training stage
        P = pool(near)
        # without replacement wherever the population allows it, the same rule as the per-cell-type
        # half (gen_1nn_t1t2.py: replace only when the pool is smaller than the number of rows needed)
        idx = rng.choice(len(P), size=min(N, len(P)), replace=len(P) < N)
        np.save(f"{OUT}/pred_1nn_sc_pop_{SP}{'_' + REP if REP else ''}_{tgt}_unknown.npy",
                P[idx].astype(np.float32))
        print(f"  {tgt}: <- {near}  emitted {len(idx)} cells of {len(P)}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
