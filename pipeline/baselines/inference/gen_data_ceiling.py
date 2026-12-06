#!/usr/bin/env python
"""Data ceiling of Tasks 1 and 2: 2,500 real cells of the target stage, scored like a prediction
(step 5 of methods/2_07_baselines_copy_resample_1nn.md).

    python pipeline/baselines/inference/gen_data_ceiling.py [mouse|zebrafish]

This is the best score that a method that emits 2,500 cells can reach: the only error left is the
sampling noise of a per-cell-type pseudobulk estimated from 2,500 cells instead of the full stage.
The draw is a subset of the population that the scorer uses as reference, so the row measures
sampling noise only; it is not an out-of-sample estimate.

The draw is random, so four independent draws are written: the first with seed 0 and three
replicates `_r0`, `_r1`, `_r2` with seeds 1000, 1001, 1002. The table averages the first draw, r0 and r1.

Input   work/embryo/datasets/<species>_data/seurat_object_<target>_processed.h5ad
Output  work/baselines/predictions/data_ceiling/pred_dataceil_<species>[_r<k>]_<target>_unknown.npy
"""
import os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from atlas_io import load_real  # noqa: E402

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
N = int(os.environ.get("N_EMIT", "2500"))
TARGETS = (["E5.25", "E6.75", "E7.75", "E8.25", "E8.5a", "E13.5"] if SP == "mouse" else
           ["hpf4.8", "hpf7", "hpf8", "hpf11", "hpf12"])
OUT = str(bpaths.pred_dir("data_ceiling"))

for tgt in TARGETS:
    X, ct, _ = load_real(tgt, SP)
    X = np.asarray(X, dtype=np.float32)
    n = min(N, len(X))
    for r, seed in enumerate([0, 1000, 1001, 1002]):
        idx = np.random.default_rng(seed).choice(len(X), size=n, replace=False)
        sfx = "" if r == 0 else f"_r{r-1}"
        o = f"{OUT}/pred_dataceil_{SP}{sfx}_{tgt}_unknown.npy"
        np.save(o, X[idx])
    print(f"  {tgt}: {n} of {len(X)} real target cells  -> pred_dataceil_{SP}_{tgt}_unknown.npy (+3 reps)")
