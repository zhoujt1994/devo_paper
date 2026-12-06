#!/usr/bin/env python
"""Average the generated pseudobulk files of the three training seeds into one file (step 6 of methods/2_13_temporal_gene_programs.md).

    python avg_seeds_pseudobulk.py --out X.npz a_s42.npz a_s1.npz a_s2.npz

Inputs:  per-seed files written by build_pseudobulk_gen.py (step 6 of methods/2_13_temporal_gene_programs.md), same cell types, stages and genes.
Outputs: the file given by --out; for the deployed model these are
         source_data/embryo/pseudobulk_gen_late_hoct_symdrop_latae200r5_3seed_td95.npz and
         source_data/embryo/pseudobulk_gen_e125_hoct_symdrop_latae200r5_3seed_tde125.npz.

What is averaged: `mean`, `frac` and `rep` (the 3 pseudo-replicate splits) are summaries per (cell type, stage, gene) on a
fixed grid, so the mean over seeds is the same kind of object. `ncell` is summed, because it is a count.

NaN handling: a cell type that is present in one seed and absent (too few rows) in another is averaged over the seeds that
have it; a cell type that is absent in every seed stays NaN and is not set to 0.
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("npz", nargs="+")
    a = ap.parse_args()
    zs = [np.load(f, allow_pickle=True) for f in a.npz]
    z0 = zs[0]
    for z in zs[1:]:
        if not np.array_equal(z["cell_types"], z0["cell_types"]):
            raise SystemExit("cell_types differ between seeds -- refusing to average")
        if not np.array_equal(z["stages"], z0["stages"]):
            raise SystemExit("stages differ between seeds -- refusing to average")
        if not np.array_equal(z["genes"], z0["genes"]):
            raise SystemExit("genes differ between seeds -- refusing to average")
    out = {}
    for k in ("mean", "rep", "frac"):
        out[k] = np.nanmean(np.stack([z[k].astype(np.float32) for z in zs]), axis=0)
    out["ncell"] = np.sum(np.stack([z["ncell"] for z in zs]), axis=0)
    for k in ("genes", "cell_types", "stages"):
        out[k] = z0[k]
    out["model"] = str(z0["model"]) + f"_avg{len(zs)}seed"
    out["per_stage"] = z0["per_stage"]
    out["seed_is_real_frame"] = z0["seed_is_real_frame"]
    cov = [int(np.isfinite(z["mean"][:, 0, 0]).sum()) for z in zs]
    print(f"  averaged {len(zs)} seeds; cell types covered per seed: {cov} -> "
          f"{int(np.isfinite(out['mean'][:, 0, 0]).sum())} in the mean")
    np.savez_compressed(a.out, **out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
