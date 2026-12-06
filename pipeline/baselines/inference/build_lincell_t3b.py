#!/usr/bin/env python
"""`lincell`: the Linear bulk (sc emission) baseline on the panel of Tasks 3 and 4 (step 4 of methods/2_08_baselines_linear.md).

A per-gene line is fitted, per cell type, through the real pseudobulk means of the four training stages of the
panel (E9.5, E10.5, E11.5, E12.5; the x values are the stage indices 0..3) and evaluated at the next index
(E13.5). The fitted change relative to the real E12.5 pseudobulk of that cell type is then added to every one
of the 12,000 E12.5 seed cells of that type. It is the same object as `perctlin_adj` of Tasks 1 and 2 (a
pseudobulk fit applied per source cell). No optimal transport is used. E13.5 is never read.

Input   work/embryo/scores/t34/pseudobulk_real_late.npz   real (cell type, stage, gene) pseudobulk grid
        work/embryo/scores/t34/seed_t34_e125_exact.npz    the 12,000 seed cells
Output  work/baselines/predictions/linear_bulk_sc/t34/pred_lincell_bal_tde125_E13.5_unknown.npy  (12000 x 1925)
        work/baselines/predictions/linear_bulk_sc/t34/seed_lincell_bal_tde125_unknown.npz        (the seed, row-aligned)

Usage: python build_lincell_t3b.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from t34_panel import SEED_NPZ, REAL_PB_NPZ  # noqa: E402

OUT = bpaths.pred_dir("linear_bulk_sc", "t34")
SEED_SRC = SEED_NPZ


def main():
    z = np.load(REAL_PB_NPZ, allow_pickle=True)
    real, stages = z["mean"], list(z["stages"].astype(str))   # (K cell types, T stages, G genes)
    cts = [c.lower() for c in z["cell_types"].astype(str)]
    i_t = len(stages) - 1                                     # target = last stage (E13.5)
    x = np.arange(i_t, dtype=float)                           # E9.5..E12.5 -> 4 points
    Y = real[:, :i_t, :]                                      # (K, 4, G)

    xm = x.mean()
    slope = np.einsum("t,ktg->kg", x - xm, Y) / ((x - xm) ** 2).sum()
    inter = Y.mean(1) - slope * xm
    ext = inter + slope * i_t                                 # fitted E13.5 per (cell type, gene)
    delta = ext - real[:, i_t - 1, :]                         # change relative to E12.5

    s = np.load(SEED_SRC, allow_pickle=True)
    X = s["seed_expr"].astype(np.float32)
    sct = np.char.lower(np.asarray(s["seed_cell_type"], dtype=str))
    if str(s["start_stage"]) != stages[i_t - 1]:
        sys.exit(f"seed start {s['start_stage']} != {stages[i_t-1]}")

    pred = X.copy()
    lut = {c: k for k, c in enumerate(cts)}
    n_hit = 0
    for c in np.unique(sct):
        k = lut.get(c)
        if k is None:
            continue                       # a seed cell type outside the panel keeps its E12.5 value
        m = sct == c
        pred[m] = X[m] + delta[k][None, :]
        n_hit += int(m.sum())

    np.save(f"{OUT}/pred_lincell_bal_tde125_E13.5_unknown.npy", pred.astype(np.float32))
    # the seed goes with it, so the row alignment that the scorer assumes is explicit
    np.savez_compressed(f"{OUT}/seed_lincell_bal_tde125_unknown.npz",
                        seed_expr=X, seed_cell_type=sct, start_stage=str(s["start_stage"]))
    print(f"saved lincell {pred.shape}: {n_hit}/{len(sct)} cells got a per-CT delta "
          f"({len(np.unique(sct))} seed cell types, {len(cts)} in the panel); "
          f"|pred-seed|={np.abs(pred - X).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
