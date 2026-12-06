#!/usr/bin/env python
"""Seed cells of Tasks 3 and 4, built once (step 1 of methods/2_14_celltype_specificity_scores.md).

Builds the evaluation zarr of the window E12.5 -> E13.5 with DEVO_EXACT_FRAME0=1, so that frame 0 is the balanced pool itself,
in order: 12,000 rows, 12,000 distinct real E12.5 cells, exactly 1,000 per cell type of the panel (scoring/t34/config.py).
Without that switch the Devo package fills every row of frame 0 by an independent random draw from the pool, which leaves
about 63% distinct cells and 953 to 1,041 cells per type. The script then writes ONE seed file that every later step reads.
The pool is drawn by `run_inference_rollout.build_rollout_test_zarr` with a fixed random generator (seed 0).

Inputs:  processed mouse atlas at E12.5 and E13.5 (eval_paths.ATLAS/mouse_data/).
Outputs: <REF>/test_zarrs_rollout/rollout_E12.5_to_E13.5_unknown_tde125.zarr (read by every inference of step 2 of methods/2_14_celltype_specificity_scores.md and by the
         inference of the comparison methods) and <T34>/seed_t34_e125_exact.npz (seed_cell_type, seed_expr, start_stage,
         stages).

Usage:
    python t34_make_seed.py                 # build (stops if the zarr exists)
    python t34_make_seed.py --rebuild       # move the existing zarr aside and build again
    python t34_make_seed.py --verify_only   # run the checks on the existing zarr
"""
import argparse
import os
import shutil
import sys

import numpy as np
import zarr

from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                                   # run_inference_rollout.py
sys.path.insert(0, str(HERE.parent / "scoring" / "t34"))       # config.py
import config as C  # noqa: E402

WINDOW = "e125"
N_CELLS = 12000
COND = "unknown"
SEED_TAG = "_tde125"
OUT = C.OUT
CANON = C.SEED_E125


def verify(zarr_path, cts):
    """Frame 0 must BE the balanced pool: exact counts, no duplicated cells."""
    z = zarr.open(zarr_path, mode="r")
    X = np.asarray(z["video"][:, 0, :], dtype=np.float32)
    ct = np.asarray(z["real_cell_type"][:, 0]).astype(str)
    n = len(X)
    distinct = len({r.tobytes() for r in X})
    per = {c: int((ct == c.lower()).sum()) for c in cts}
    print(f"  rows            {n}")
    print(f"  distinct cells  {distinct} ({distinct / n:.1%})")
    print(f"  cell types      {len(set(ct))}")
    bad = {c: v for c, v in per.items() if v != N_CELLS // len(cts)}
    for c in cts:
        print(f"    {c:34s} {per[c]}")
    ok = True
    if distinct != n:
        print(f"  FAIL: {n - distinct} duplicated rows -- frame 0 is not the exact pool")
        ok = False
    if bad:
        print(f"  FAIL: per-type counts off {N_CELLS // len(cts)}: {bad}")
        ok = False
    if ok:
        print(f"  OK: {n} rows, all distinct, exactly {N_CELLS // len(cts)} per cell type")
    return ok, X, ct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="archive an existing zarr and build again")
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    import run_inference_rollout as R  # noqa: E402

    stages = C.WINDOWS[WINDOW]
    cts = C.CELL_TYPES[WINDOW]
    name = f"rollout_{stages[0]}_to_{stages[-1]}_{COND}{SEED_TAG}"
    zpath = f"{R.TEST_ZARR_DIR}/{name}.zarr"
    print(f"window={WINDOW}  stages={stages}  n_cells={N_CELLS}  cell types={len(cts)}")
    print(f"zarr: {zpath}")

    if args.verify_only:
        ok, _, _ = verify(zpath, cts)
        sys.exit(0 if ok else 1)

    if os.path.exists(zpath):
        if not args.rebuild:
            sys.exit(f"FATAL: {zpath} exists. Re-run with --rebuild to archive and replace it.")
        arch = f"{zpath}.pre_exact_seed"
        if os.path.exists(arch):
            shutil.rmtree(arch)
        shutil.move(zpath, arch)
        print(f"archived old zarr -> {arch}")
    for lk in (f"{zpath}.lock",):
        if os.path.exists(lk):
            os.remove(lk)

    os.environ["DEVO_EXACT_FRAME0"] = "1"      # frame 0 = the pool itself, in order
    built = R.build_rollout_test_zarr(stages, COND, "mouse", n_cells=N_CELLS,
                                      seed_cts=cts, seed_tag=SEED_TAG)
    print(f"built {built}")

    ok, X, ct = verify(zpath, cts)
    if not ok:
        sys.exit("FATAL: seed verification failed; downstream runs must not use this zarr")

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(CANON, seed_cell_type=ct, seed_expr=X,
                        start_stage=stages[0], stages=np.array(stages))
    print(f"wrote canonical seed {CANON}")


if __name__ == "__main__":
    main()
