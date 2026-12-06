#!/usr/bin/env python
"""`otrajlin`: per-cell linear extrapolation along optimal-transport ancestors, the Linear sc baseline of
Tasks 3 and 4 (step 5 of methods/2_08_baselines_linear.md; second half, after data_prep/ot_trace_seed_late.py).

For each of the 12,000 E12.5 seed cells: find its column in the E11.5 -> E12.5 coupling, take the row with the
largest mass as its E11.5 ancestor, and chain this back through E10.5 -> E11.5 and E9.5 -> E10.5. Then fit a
per-gene least-squares line through the four (day, expression) points 9.5, 10.5, 11.5, 12.5 and evaluate it at
day 13.5. A seed cell that cannot be traced keeps its E12.5 expression. The prediction is row-aligned to the
seed. E13.5 is never read.

The subsample indices of each stage are derived again with the same deterministic function and the same forced
seed set that the couplings used (20,000 cells per stage, random generator seeded by the md5 of the stage name).

Input   work/baselines/predictions/linear_sc/t34/otrajlin_seed_rows.npy, otrajlin_tm_<s1>_<s2>.npy  (ot_trace_seed_late.py)
        work/embryo/scores/t34/seed_t34_e125_exact.npz, processed atlas of E9.5, E10.5, E11.5, E12.5
Output  work/baselines/predictions/linear_sc/t34/pred_otrajlin_bal_tde125_E13.5_unknown.npy  (12000 x 1925)
        work/baselines/predictions/linear_sc/t34/seed_otrajlin_bal_tde125_unknown.npz

Usage: python ot_trace_build_linear.py
"""
import sys, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from t34_panel import SEED_NPZ  # noqa: E402
from atlas_io import load_real  # noqa: E402

TD = bpaths.pred_dir("linear_sc", "t34")


def deterministic_stage_subsample(stage, n, max_cells):
    """Copy of deterministic_stage_subsample of the optimal-transport builder (precompute_ot_moscot_v2_all),
    inlined so that this script does not need moscot. It must behave identically or the indices will not
    match the coupling."""
    import hashlib
    if n <= max_cells:
        return np.arange(n)
    sd = int(hashlib.md5(stage.encode()).hexdigest()[:8], 16)
    return np.sort(np.random.default_rng(sd).choice(n, max_cells, replace=False))


CHAIN = ["E9.5", "E10.5", "E11.5", "E12.5"]
DAYS = np.array([9.5, 10.5, 11.5, 12.5])
TARGET_DAY = 13.5
MAXC = 20000

seed_rows = np.load(f"{TD}/otrajlin_seed_rows.npy")
seed = np.load(SEED_NPZ, allow_pickle=True)
Xseed = seed["seed_expr"].astype(np.float32)
forced = np.unique(seed_rows[seed_rows >= 0])

# ---- per-stage expression (1925 genes) + the subsample indices that the coupling indexed ----
Xs, idxs = {}, {}
for s in CHAIN:
    X, _, _ = load_real(s, "mouse")
    idx = deterministic_stage_subsample(s, len(X), MAXC)
    if s == "E12.5":
        idx = np.sort(np.union1d(idx, forced[forced < len(X)]))
    idxs[s] = idx
    Xs[s] = X[idx].astype(np.float32)
    print(f"  {s}: {len(X)} cells -> subsample {len(idx)}", flush=True)

pos = {s: {int(v): k for k, v in enumerate(idxs[s])} for s in CHAIN}   # real row -> coupling index

tm = {(a, b): np.load(f"{TD}/otrajlin_tm_{a}_{b}.npy", mmap_mode="r")
      for a, b in zip(CHAIN[:-1], CHAIN[1:])}
for k, v in tm.items():
    print(f"  coupling {k[0]}->{k[1]}: {v.shape}", flush=True)

# ---- backward argmax chain: E12.5 col -> E11.5 -> E10.5 -> E9.5 ----
anc = {}
cols125 = np.array([pos["E12.5"].get(int(r), -1) for r in seed_rows])
print(f"seed cells mapped into the E12.5 coupling: {(cols125 >= 0).sum()}/{len(cols125)}", flush=True)

back = {}
for (a, b) in [("E11.5", "E12.5"), ("E10.5", "E11.5"), ("E9.5", "E10.5")]:
    M = np.asarray(tm[(a, b)])
    back[(a, b)] = np.asarray(M.argmax(axis=0))       # for each target col -> best source row
    print(f"  argmax {a}<-{b} done", flush=True)

i115 = np.where(cols125 >= 0, back[("E11.5", "E12.5")][np.clip(cols125, 0, None)], -1)
i105 = np.where(i115 >= 0, back[("E10.5", "E11.5")][np.clip(i115, 0, None)], -1)
i95 = np.where(i105 >= 0, back[("E9.5", "E10.5")][np.clip(i105, 0, None)], -1)

ok = (cols125 >= 0) & (i115 >= 0) & (i105 >= 0) & (i95 >= 0)
print(f"fully traced seed cells: {ok.sum()}/{len(ok)}", flush=True)

# ---- per-cell least squares over the 4 traced points, extrapolate to E13.5 ----
xm = DAYS.mean(); den = ((DAYS - xm) ** 2).sum()
pred = Xseed.copy()                                    # untraced cells fall back to copy (no change)
sel = np.where(ok)[0]
for s in range(0, len(sel), 2000):
    blk = sel[s:s + 2000]
    Y = np.stack([Xs["E9.5"][i95[blk]], Xs["E10.5"][i105[blk]],
                  Xs["E11.5"][i115[blk]], Xs["E12.5"][cols125[blk]]], axis=1)   # (B,4,G)
    slope = np.einsum("t,btg->bg", DAYS - xm, Y - Y.mean(1, keepdims=True)) / den
    pred[blk] = (Y.mean(1) + slope * (TARGET_DAY - xm)).astype(np.float32)
    print(f"  fitted {min(s+2000, len(sel))}/{len(sel)}", flush=True)

np.save(f"{TD}/pred_otrajlin_bal_tde125_E13.5_unknown.npy", pred)
sd = dict(np.load(SEED_NPZ, allow_pickle=True))
np.savez_compressed(f"{TD}/seed_otrajlin_bal_tde125_unknown.npz", **sd)
print(f"saved otrajlin {pred.shape}  |pred-seed|={np.abs(pred-Xseed).mean():.4f}  "
      f"traced {100*ok.mean():.1f}%", flush=True)
print("OT_TRAJ_LINEAR_DONE")
