#!/usr/bin/env python
"""Step 2 of methods/3_01_organoid_atlases_and_trajectories.md: CCA integration of every pair of consecutive culture days of one study.

Same recipe as the embryo pipeline:
  * joint PCA on the merged pair (shared basis) -> obsm['X_pca']
  * ALLCools SeuratIntegration(dim_red='pca-cca'), find_anchor k_anchor=5 / k_score=30 / k_filter=200, scale_list=[True, True],
    n_features=200, n_components=30
  * integrate(key_correct='X_pca', row_normalize=False, k_weight=100, sd=1); row_normalize=False keeps the PCA magnitude and
    needs the patched ALLCools that the embryo pipeline describes.
The cells of a day are the deterministic subsample (at most 20,000 cells) of organoid_common, so the saved X_corr rows are the
cells that the OT step uses. The gene space is the 2,000 HVGs of the study (DEVO_ORG_COUPLING_SPACE=hvg, the default).

Usage   python organoid_cca.py --organ <study> --alltime          (environment with ALLCools)
Inputs  the atlas files of step 1 of methods/3_01_organoid_atlases_and_trajectories.md (through modules/organoid_common.py)
Output  WORK/organoid_disease/organoid_cca/<study>_hvg/integration_day<d1>_day<d2>.npz  (X_corr_1, X_corr_2, n_anchors)
"""
import os, argparse, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, anndata, scanpy as sc
from scipy.sparse import issparse
from ALLCools.integration.seurat_class import SeuratIntegration

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK
import organoid_common as oc

OUT_ROOT = str(WORK / "organoid_disease" / "organoid_cca")


def col_var(X):
    if issparse(X):
        mean = np.asarray(X.mean(0)).ravel()
        return np.asarray(X.multiply(X).mean(0)).ravel() - mean ** 2
    return np.asarray(X).var(0)


def build_stage_adata(adata, day, gene_list, config=None):
    """AnnData of the per-stage deterministic subsample, matching load_stage_matrix's
    cells/order exactly.

    GENE SPACE: when `adata` is the HVG coupling object (load_coupling_adata), it is ALREADY
    restricted to that study's HVGs and lognormed over them -- so do not re-subset to the 1925
    panel. Only 423 of 2000 HVGs are in the panel, so subsetting here would throw away 79% of
    the variable genes the coupling exists to see."""
    rows = oc.stage_cell_indices(adata, day)
    sub = oc.deterministic_stage_subsample(
        oc.stage_subsample_key(config, day) if config is not None else day, len(rows))
    a = adata[rows[sub]].copy()
    if gene_list is not None:
        a = a[:, gene_list].copy()
    a.obs_names = [f"d{day}_{i}" for i in range(a.n_obs)]
    return a


def cca_pair(adata, gene_list, d1, d2, out, organ, n_components, max_cc_cells, config=None):
    if os.path.exists(out):
        print(f"exists: {out}; skip", flush=True)
        return
    t0 = time.time()
    a1 = build_stage_adata(adata, d1, gene_list, config)
    a2 = build_stage_adata(adata, d2, gene_list, config)
    print(f"day{d1}:{a1.n_obs}  day{d2}:{a2.n_obs}  genes:{a1.n_vars}", flush=True)

    # drop genes that are zero-variance in either stage (CCA/PCA safety)
    var_mask = (col_var(a1.X) > 0) & (col_var(a2.X) > 0)
    gk = np.asarray(a1.var_names)[var_mask]
    a1, a2 = a1[:, gk].copy(), a2[:, gk].copy()
    print(f"after zero-var filter: {len(gk)} genes", flush=True)

    # joint PCA on MERGED (shared basis) -> per-stage X_pca
    combined = anndata.concat([a1, a2])
    sc.tl.pca(combined, n_comps=n_components)
    n1 = a1.n_obs
    a1.obsm["X_pca"] = combined.obsm["X_pca"][:n1].copy()
    a2.obsm["X_pca"] = combined.obsm["X_pca"][n1:].copy()
    del combined

    integ = SeuratIntegration()
    integ.find_anchor([a1, a2], k_local=None, key_local="X_pca", k_anchor=5, key_anchor="X",
                      dim_red="pca-cca", max_cc_cells=max_cc_cells, k_score=30, k_filter=200,
                      scale_list=[True, True], n_components=n_components, n_features=200,
                      alignments=[[[0], [1]]])
    na = integ.anchor[(0, 1)].shape[0]
    # row_normalize=False -> patched ALLCools keeps raw PCA magnitude (the L2-fix)
    corrected = integ.integrate(key_correct="X_pca", row_normalize=False,
                                n_components=n_components, k_weight=100, sd=1,
                                alignments=[[[0], [1]]])
    # cast to float32 -- ALLCools returns object-dtype arrays when both datasets have
    # equal cell counts (np.array(list, dtype=object) quirk); values are intact.
    corrected = [np.asarray(c, dtype=np.float32) for c in corrected]
    np.savez(out, X_corr_1=corrected[0], X_corr_2=corrected[1],
             n1=a1.n_obs, n2=a2.n_obs, n_anchors=na, day1=d1, day2=d2,
             row_normalize=False, dim_red="pca-cca", organ=organ)
    print(f"saved {out}  std={corrected[0].std():.3f} anchors={na}  ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", default="brain")
    ap.add_argument("--pair_idx", type=int, default=None, help="single pair; omit with --all_pairs")
    ap.add_argument("--all_pairs", action="store_true", help="loop all consecutive pairs in one process (one h5ad read)")
    ap.add_argument("--alltime", action="store_true",
                    help="Use the FULL day chain (training + held-out) instead of ot_days, "
                         "and only compute pairs whose npz is missing (fills held-out pairs).")
    ap.add_argument("--n_components", type=int, default=30)
    ap.add_argument("--max_cc_cells", type=int, default=50000)
    args = ap.parse_args()

    cfg = oc.ORGANOID_CONFIG[args.organ]
    ot_days = oc.alltime_days(args.organ) if args.alltime else cfg["ot_days"]
    out_dir = os.path.join(OUT_ROOT, args.organ + ("" if oc.COUPLING_SPACE == "panel" else "_hvg"))
    os.makedirs(out_dir, exist_ok=True)
    # HVG coupling space: CCA/OT run on this study's HVGs from the FULL atlas, not the 1925 model panel.
    # DEVO_ORG_COUPLING_SPACE=panel couples in the panel instead.
    adata = oc.load_coupling_adata(cfg, ot_days)
    if adata is not None:
        gene_list = None                      # already in HVG space
        print(f"    coupling space: {adata.n_vars} HVGs", flush=True)
    else:
        gene_list = np.load(oc.GENE_LIST_PATH, allow_pickle=True)
        adata = oc.load_organoid_adata(cfg)
        print("    coupling space: 1925-gene panel", flush=True)

    if args.all_pairs or args.alltime:
        pairs = list(range(len(ot_days) - 1))
    else:
        assert args.pair_idx is not None and 0 <= args.pair_idx < len(ot_days) - 1
        pairs = [args.pair_idx]
    for pi in pairs:
        d1, d2 = ot_days[pi], ot_days[pi + 1]
        out = os.path.join(out_dir, f"integration_day{d1}_day{d2}.npz")
        if args.alltime and os.path.exists(out):
            print(f"skip existing {os.path.basename(out)}", flush=True)
            continue
        cca_pair(adata, gene_list, d1, d2, out, args.organ, args.n_components,
                 args.max_cc_cells, cfg)


if __name__ == "__main__":
    main()
