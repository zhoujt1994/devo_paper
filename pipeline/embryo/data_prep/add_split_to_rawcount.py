#!/usr/bin/env python
"""Copy the per-frame `split` array of the all-time-point zarr into its raw-count mirror (step 5 of methods/2_03_embryo_conditions_and_training_data.md).

The raw-count builder (step 5 of methods/2_03_embryo_conditions_and_training_data.md) copies the arrays stage, species, real_cell_type, drug, disease, growth_factor and neigh_graph, but
not `split`. Without `split` the data loader cannot apply DEVO_TRAIN_SPLIT_ONLY and trains the held-out stages. This script
adds the array.

Input   $DEVO_PAPER_WORK/embryo/zarr/devo_<species>_ot_alltime_data.zarr            (step 2 of methods/2_02_embryo_ot_trajectories.md)
Output  $DEVO_PAPER_WORK/embryo/zarr_rawcount/devo_<species>_ot_alltime_data.zarr   (array `split` added)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import zarr

SRC_DIR = WORK / "embryo" / "zarr"
DST_DIR = WORK / "embryo" / "zarr_rawcount"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", nargs="+", default=["mouse", "zebrafish", "human"])
    args = ap.parse_args()
    for species in args.species:
        name = f"devo_{species}_ot_alltime_data.zarr"
        src = zarr.open_group(str(SRC_DIR / name), mode="r")
        dst = zarr.open_group(str(DST_DIR / name), mode="a", zarr_format=2)
        arr = src["split"]
        out = dst.create_array("split", shape=arr.shape, dtype=arr.dtype, chunks=arr.chunks, overwrite=True)
        for s in range(0, arr.shape[0], 10000):
            e = min(s + 10000, arr.shape[0])
            out[s:e] = arr[s:e]
        print(f"{species}: split {arr.shape} copied")
