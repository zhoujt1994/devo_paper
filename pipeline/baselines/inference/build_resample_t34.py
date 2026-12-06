#!/usr/bin/env python
"""Resample floor and Data ceiling of Tasks 3 and 4 (step 7 of methods/2_07_baselines_copy_resample_1nn.md).

For each of the 12 cell types of the panel, N_DRAW = 1,000 real cells of that type are drawn WITH replacement
from one stage and their mean is taken; this is repeated in SEEDS = 3 independent repeats. N_DRAW equals the
number of seed cells per cell type, so the row is compared with the models at the same number of cells.
    --which resample   draws from E12.5, the last training stage: the Resample floor. On this panel it is also
                       the 1-NN (cell retrieval) baseline, because the training stage nearest to E13.5 is E12.5;
                       it is computed once and reported as Resample.
    --which dataceil   draws from E13.5, the held-out target: the score of a perfect model at this sample size.
The random generator of (cell type k, repeat s) is numpy default_rng(10000 + 100*s + k).
The Task 3 and 4 scorer reads the two files and writes the rows
`[base] resample / 1-NN sc (same CT, E12.5, n=1000) s<k>` and `[base] data ceiling (real E13.5, n=1000) s<k>`.

Input   work/embryo/datasets/mouse_data/seurat_object_{E12.5,E13.5}_processed.h5ad
Output  work/baselines/predictions/resample/t34/resample_e125_3seed.npz       (mean: 12 x 3 x 1925)
        work/baselines/predictions/data_ceiling/t34/dataceil_e125_3seed.npz

Usage: python build_resample_t34.py                  -> resample_e125_3seed.npz
       python build_resample_t34.py --which dataceil -> dataceil_e125_3seed.npz
"""
import argparse
import sys
from pathlib import Path

import anndata
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from t34_panel import CELL_TYPES_LATE  # noqa: E402

WINDOW = "e125"
N_DRAW = 1000                # = cells per cell type of the Task 3 and 4 seed
SEEDS = 3

# The same construction serves two rows, which differ only in the stage that is drawn from.
PRESETS = {"resample": "E12.5", "dataceil": "E13.5"}
METHOD = {"resample": "resample", "dataceil": "data_ceiling"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="resample", choices=sorted(PRESETS))
    args = ap.parse_args()
    SRC_STAGE = PRESETS[args.which]
    OUT = f"{bpaths.pred_dir(METHOD[args.which], 't34')}/{args.which}_{WINDOW}_{SEEDS}seed.npz"
    print(f"{args.which}: drawing {SEEDS} x {N_DRAW} cells per cell type from {SRC_STAGE}")

    cts = CELL_TYPES_LATE
    ad = anndata.read_h5ad(bpaths.atlas_h5ad("mouse", SRC_STAGE), "r").to_memory()
    ct_all = ad.obs["cell_type"].astype(str).values
    genes = np.asarray(ad.var_names, dtype=str)
    G = ad.shape[1]
    K = len(cts)

    mean = np.full((K, SEEDS, G), np.nan, np.float32)
    ncell = np.zeros(K, np.int64)
    X = ad.X
    for k, c in enumerate(cts):
        idx = np.flatnonzero(ct_all == c)
        ncell[k] = idx.size
        if idx.size == 0:
            print(f"  [skip] {c}: absent at {SRC_STAGE}")
            continue
        blk = np.asarray(X[np.sort(idx), :], dtype=np.float32)
        if hasattr(blk, "toarray"):
            blk = blk.toarray()
        for s in range(SEEDS):
            # seeded per (cell type, repeat): a repeat is reproducible on its own, and a cell type that is
            # added later cannot shift the draw of another one
            rng = np.random.default_rng(10_000 + 100 * s + k)
            take = rng.choice(blk.shape[0], size=N_DRAW, replace=True)
            mean[k, s] = blk[take].mean(0)
        print(f"  {c:34s} {idx.size} cells -> {SEEDS} x {N_DRAW} drawn with replacement")

    np.savez_compressed(OUT, mean=mean, genes=genes, cell_types=np.array(cts),
                        n_draw=N_DRAW, seeds=SEEDS, src_stage=SRC_STAGE, ncell=ncell)
    print(f"\nsaved {OUT}  mean{mean.shape}")


if __name__ == "__main__":
    main()
