#!/usr/bin/env python
"""Replicate draws of the Linear sc baseline, without refitting (step 3 of methods/2_08_baselines_linear.md).

    python pipeline/baselines/inference/gen_linear_sc_replicates.py                              # mouse
    LINBASE_SPECIES=zebrafish python pipeline/baselines/inference/gen_linear_sc_replicates.py   # zebrafish

The fit of the Linear sc baseline is per trajectory: fit_pergene_linear_batch(x, Y) takes Y of shape
(B, T, G) and returns slope and intercept of shape (B, G) from the values of each trajectory alone.
An emitted row is therefore a deterministic function of its own trajectory, and the sample of 2,500
trajectories is a subsample of a fixed pool of predictions. This script predicts once for every
trajectory of the pool (40,000 trajectories, seed 0, the same pool as the first draw) with the
2-adjacent-day fit, and draws 2,500 rows per replicate with seeds 1000, 1001, 1002 (`_r0`, `_r1`,
`_r2`). It also regenerates the first draw (seed 0) from the pool and checks that it is identical to
the file written by compute_linear_baselines_{otv4,xspecies}.py; it exits with an error otherwise and
never overwrites that file. The table averages the first draw, r0 and r1.

Options (environment): LINBASE_SPECIES (default mouse), and the options of the imported module
(LINBASE_ZARR, LINBASE_TAG, DEVO_HELDOUT_CT), whose defaults are the values of the paper:
mouse -> tag `alltime_hoct`, holdout on; zebrafish -> tag `alltime`.

Inputs  as compute_linear_baselines_otv4.py (mouse) or compute_linear_baselines_xspecies.py (zebrafish),
        and work/baselines/predictions/linear_sc/pred_traj_linear_adj_<tag>_<target>_unknown.npy (first draw)
Outputs work/baselines/predictions/linear_sc/pred_traj_linear_adj_<tag>_r<k>_<target>_unknown.npy
        work/baselines/predictions/linear_sc/srcct_traj_linear_adj_<tag>_r<k>_<target>_unknown.npy
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# Mouse goes through compute_linear_baselines_otv4 (mouse pair list, mouse atlas); every other
# species through compute_linear_baselines_xspecies, which resolves its pairs with
# get_pairs("heldout", SPECIES). Both expose the same fit / predict / sample helpers.
_SP = os.environ.get("LINBASE_SPECIES", "mouse")
os.environ.setdefault("LINBASE_SPECIES", _SP)   # the species module reads the same variable (its own default is zebrafish)
if _SP == "mouse":
    import compute_linear_baselines_otv4 as L      # noqa: E402  (reads LINBASE_* at import)
else:
    import compute_linear_baselines_xspecies as L  # noqa: E402

REPS = {"": 0, "_r0": 1000, "_r1": 1001, "_r2": 1002}


def main():
    pairs = (sorted(set(L.get_pairs("heldout", L.SPECIES))) if _SP != "mouse"
             else sorted(set(L.SEEN_PAIRS) | set(L.HELDOUT_PAIRS)))
    print(f"species={_SP}  TAG={L.TAG}  pairs={len(pairs)}  N_B1={L.N_B1}  pool=N_BULK {L.N_BULK} (seed 0, FIXED)")
    bulk, bulk_ct = L.load_bulk_sample(seed=0)          # the pool is fixed; only the draw varies
    ok = bad = 0
    for target, source in pairs:
        tday, sday = L.stage_to_day(target), L.stage_to_day(source)
        d1, d2 = L.adj_days(tday)
        i1 = int(np.argmin(np.abs(L.TRAINING_DAYS - d1)))
        i2 = int(np.argmin(np.abs(L.TRAINING_DAYS - d2)))
        # One fit over the whole pool, per trajectory: row i of `pool_pred` is what this baseline
        # emits for trajectory i in any sample.
        m, b = L.fit_pergene_linear_batch(np.array([d1, d2], dtype=np.float64),
                                          bulk[:, [i1, i2], :])
        pool_pred = L.predict_linear(m, b, tday).astype(np.float32)
        srcf = L.nearest_training_frame_idx(sday)
        pool_ct = np.asarray(bulk_ct)[:, srcf].astype(str)
        for sfx, seed in REPS.items():
            idx = L.sample_trajectories_by_source_ct(bulk_ct, source, sday, n=L.N_B1, seed=seed)
            pred = pool_pred[idx]
            _tagseg = (f"{L.TAG}{sfx}_" if _SP != "mouse" else f"{L.TAG}{sfx}_")
            o = f"{L.OUTDIR_PRED}/pred_traj_linear_adj_{_tagseg}{target}_unknown.npy"
            if sfx == "":
                # Check of equivalence: the pool path must reproduce the file of the first draw exactly.
                if os.path.exists(o):
                    same = np.array_equal(np.load(o), pred)
                    print(f"  {target:7s} first draw reproduced from the pool: {same}")
                    ok, bad = (ok + 1, bad) if same else (ok, bad + 1)
                    continue                      # never overwrite the first draw
            np.save(o, pred)
            np.save(f"{L.OUTDIR_PRED}/srcct_traj_linear_adj_{_tagseg}{target}_unknown.npy",
                    pool_ct[idx])
        print(f"  {target:7s} pool {pool_pred.shape} -> 3 replicate draws of {L.N_B1}")
    print(f"\nfirst draw reproduced for {ok} targets, MISMATCH for {bad}")
    if bad:
        sys.exit("the first draw was not reproduced: the pool path is not equivalent to the fit")


if __name__ == "__main__":
    main()
