#!/usr/bin/env python
"""Optimal-transport couplings E9.5 -> E10.5 -> E11.5 -> E12.5 that contain the seed cells of Tasks 3 and 4
(step 5 of methods/2_08_baselines_linear.md; first half of the `otrajlin` baseline = Linear sc on Tasks 3 and 4).

Purpose: the per-trajectory linear baseline needs, for each of the 12,000 E12.5 seed cells, its ancestors at
E11.5, E10.5 and E9.5. The training zarr cannot supply them, because it subsamples 20,000 cells per stage and
holds only a small part of the seed cells. This script therefore solves the three couplings again, with the
E12.5 subsample FORCED to include every seed cell (the seed cells are located in the real E12.5 matrix by the
md5 of their expression row) plus the usual deterministic background subsample.

Solver settings, identical to the couplings of the training data (the functions are imported from the
optimal-transport builders of the embryo data preparation, not copied):
  joint space `X_pcaS` of the fixed-CCA integration (folder pca-cca_rnF), epsilon 0.005, tau_a per stage pair
  from TAU_A_REF (default 0.95), tau_b 0.99995, uniform marginals, no cost scaling, and low-rank Sinkhorn
  (rank 2000, batch_size 3000) whenever the smaller stage has more than 2,500 cells.
Two guards: E13.5 is never loaded (it is the target), and the stage subsample is the deterministic one
(`deterministic_stage_idx=True`), so that the indices can be derived again by ot_trace_build_linear.py.

Environment (moscot, JAX; the environment of the optimal-transport step)
    BL_OT_CODE             folder that holds precompute_ot_moscot_v2_all.py
                           (default: pipeline/embryo/data_prep of this repository)
    BL_OT_INTEGRATION_DIR  folder with integration_<s1>_<s2>.npz of the fixed-CCA integration
                           (default: work/embryo/ot/allcools_integrations/pca-cca_rnF)
Input   work/embryo/scores/t34/seed_t34_e125_exact.npz, the processed atlas of E12.5, the inputs of the imported loader
Output  work/baselines/predictions/linear_sc/t34/otrajlin_seed_rows.npy       row of each seed cell in real E12.5
        work/baselines/predictions/linear_sc/t34/otrajlin_tm_<s1>_<s2>.npy    three transport matrices (float32)

Usage: python ot_trace_seed_late.py
"""
import os, sys, hashlib, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from t34_panel import SEED_NPZ  # noqa: E402
from atlas_io import load_real  # noqa: E402

OT_CODE = os.environ.get("BL_OT_CODE", str(bpaths.REPO / "pipeline" / "embryo" / "data_prep"))
sys.path.insert(0, OT_CODE)
import precompute_ot_moscot_v2_all as base                       # noqa: E402
TAU_A_REF = base.TAU_A_REF                                        # same table as the training couplings
from moscot.problems.time import TemporalProblem                 # noqa: E402

base.INTEGRATION_DIR = os.environ.get(                           # fixed-CCA integration
    "BL_OT_INTEGRATION_DIR", str(bpaths.WORK / "embryo" / "ot" / "allcools_integrations" / "pca-cca_rnF"))
OUTD = bpaths.pred_dir("linear_sc", "t34")
CHAIN = ["E9.5", "E10.5", "E11.5", "E12.5"]                       # E13.5 deliberately absent
DAYS = {"E9.5": 9.5, "E10.5": 10.5, "E11.5": 11.5, "E12.5": 12.5}
TARGET_DAY = 13.5

cfg = base.SPECIES_CONFIG["mouse"].copy()
assert "E13.5" not in CHAIN, "E13.5 must never enter the fit -- it is the target"

# ---- 1. locate the seed cells inside the real E12.5 matrix, so they can be force-included ----
seed = np.load(SEED_NPZ, allow_pickle=True)
X = seed["seed_expr"].astype(np.float32)
E125, _, _ = load_real("E12.5", "mouse")
h = {}
for i in range(len(E125)):
    h.setdefault(hashlib.md5(np.asarray(E125[i], np.float32).tobytes()).hexdigest(), []).append(i)
seed_rows, miss = [], 0
for i in range(len(X)):
    c = h.get(hashlib.md5(X[i].tobytes()).hexdigest())
    if c:
        seed_rows.append(c[0])
    else:
        seed_rows.append(-1); miss += 1
seed_rows = np.asarray(seed_rows)
print(f"seed cells located in real E12.5: {(seed_rows >= 0).sum()}/{len(X)} (missing {miss})",
      flush=True)
np.save(f"{OUTD}/otrajlin_seed_rows.npy", seed_rows)

# force-include every located seed cell in the E12.5 subsample, then top up with a background
FORCE = {"E12.5": np.unique(seed_rows[seed_rows >= 0])}
_orig = base.deterministic_stage_subsample


def subsample(stage, n, max_cells):
    idx = _orig(stage, n, max_cells)
    f = FORCE.get(stage)
    if f is None:
        return idx
    keep = np.union1d(idx, f[f < n])
    print(f"    [{stage}] subsample {len(idx)} -> {len(keep)} (forced {len(f)} seed cells)",
          flush=True)
    return np.sort(keep)


base.deterministic_stage_subsample = subsample

# ---- 2. solve the three consecutive couplings with the settings of the training couplings ----
couplings, stage_idx = {}, {}
for s1, s2 in zip(CHAIN[:-1], CHAIN[1:]):
    print(f"\n=== {s1} -> {s2} ===", flush=True)
    ap = base.load_pair_with_integration(s1, s2, cfg, deterministic_stage_idx=True)
    tp = TemporalProblem(ap).prepare(time_key="day", joint_attr="X_pcaS", policy="sequential")
    tau_a = TAU_A_REF.get((s1, s2), 0.95)
    sn = ap.obs["stage_name"].astype(str).values
    n_min = int(min((sn == s1).sum(), (sn == s2).sum()))
    kw = dict(epsilon=0.005, tau_a=tau_a, tau_b=0.99995)
    if n_min > 2500:
        kw.update(rank=2000, batch_size=3000)
    tp = tp.solve(**kw)
    sol = tp.solutions[(cfg["stage_times"][s1], cfg["stage_times"][s2])]
    tm = np.asarray(sol.transport_matrix)
    couplings[(s1, s2)] = tm
    stage_idx[s1] = np.where(sn == s1)[0]
    stage_idx[s2] = np.where(sn == s2)[0]
    print(f"  solved tau_a={tau_a} {'rank-2k' if 'rank' in kw else 'full-rank'} "
          f"n_min={n_min} tm={tm.shape}", flush=True)
    np.save(f"{OUTD}/otrajlin_tm_{s1}_{s2}.npy", tm.astype(np.float32))
print("\nOT_TRACE_COUPLINGS_DONE", flush=True)
