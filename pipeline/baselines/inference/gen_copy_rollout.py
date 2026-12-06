#!/usr/bin/env python
"""Copy floor of the rollout: the cells at the start of the chain, carried forward unchanged
(step 2 of methods/2_07_baselines_copy_resample_1nn.md).

    python pipeline/baselines/inference/gen_copy_rollout.py [mouse|zebrafish]

A rollout starts from real cells at the first stage and generates every later stage from its own
output. The matched floor takes the exact frame-0 cells of the rollout test zarr and emits them
unchanged at every later stage, so that it is row-aligned to the chain. Its transition map is the
identity (every cell keeps the cell type that it started with).

Input   <TEST_ZARR_ROLL of lib/bpaths.py>/rollout_E3.5_to_E13.5_unknown.zarr              (mouse)
        <TEST_ZARR_ROLL of lib/bpaths.py>/zebrafish_rollout_hpf3.3_to_hpf24_unknown.zarr  (zebrafish)
Output  work/baselines/predictions/copy/pred_copyroll_<stage>_unknown.npy, one file per stage after the first
"""
import os, sys
from pathlib import Path
import numpy as np, zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
ZP = {"mouse": f"{bpaths.TEST_ZARR_ROLL}/rollout_E3.5_to_E13.5_unknown.zarr",
      "zebrafish": f"{bpaths.TEST_ZARR_ROLL}/zebrafish_rollout_hpf3.3_to_hpf24_unknown.zarr"}[SP]
if not os.path.isdir(ZP):
    raise SystemExit(f"no rollout test zarr for {SP}: {ZP}")
OUT = str(bpaths.pred_dir("copy"))

z = zarr.open(ZP, mode="r")
stages = [str(x) for x in np.asarray(z["stage"][0], dtype=str)]
norm = lambda s: {"E7": "E7.0", "E8": "E8.0", "E8.5": "E8.5a"}.get(
    s.replace("embryonic day ", "E").replace("hours postfertilization ", "hpf").strip(),
    s.replace("embryonic day ", "E").replace("hours postfertilization ", "hpf").strip())
seed = np.asarray(z["video"][:, 0, :], dtype=np.float32)      # frame 0 = the real cells that start the chain
print(f"{SP}: seed {norm(stages[0])} {seed.shape} -> copied to {len(stages)-1} later stages")
for f in range(1, len(stages)):
    t = norm(stages[f])
    np.save(f"{OUT}/pred_copyroll_{t}_unknown.npy", seed)
print("DONE")
