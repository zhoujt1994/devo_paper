#!/usr/bin/env python
"""Copy floor of Tasks 1, 2, 5 and 6: the exact source cells of the test zarr (step 2 of methods/2_07_baselines_copy_resample_1nn.md).

    python pipeline/baselines/inference/gen_copy_exact.py [mouse|zebrafish]

Prediction row i is source row i of the test zarr of the pair, unchanged. This is the per-cell floor
("what if this cell did not change"). It is different from the tag `copy_source` of
compute_linear_baselines_otv4.py, which draws cells with replacement from the whole source stage and
has no row correspondence with the test zarr. Tasks 5 and 6 pair prediction row i with source row i,
so they need this file.

Input   <TEST_ZARR of lib/bpaths.py>/[zebrafish_]<src>_<tgt>_unknown.zarr   (array `video`, frame 0)
Output  work/baselines/predictions/copy/pred_copyexact[_zebra]_<tgt>_unknown.npy   (2,500 x 1,925, float32)
"""
import os, sys
from pathlib import Path
import numpy as np, zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
SFX = "" if SP == "mouse" else "_zebra"
TZD, OUT = str(bpaths.TEST_ZARR), str(bpaths.pred_dir("copy"))

n = 0
for fn in sorted(os.listdir(TZD)):
    if not fn.endswith("_unknown.zarr"):
        continue
    if (SP == "zebrafish") != fn.startswith("zebrafish"):
        continue
    pair = fn[:-len("_unknown.zarr")].replace("zebrafish_", "")
    if pair.count("_") != 1:
        continue
    tgt = pair.split("_")[1]
    S = np.asarray(zarr.open(f"{TZD}/{fn}", mode="r")["video"][:, 0, :], dtype=np.float32)
    np.save(f"{OUT}/pred_copyexact{SFX}_{tgt}_unknown.npy", S)
    print(f"  {tgt}: {S.shape} (row-aligned)", flush=True)
    n += 1
print(f"DONE {SP}: {n} targets")
