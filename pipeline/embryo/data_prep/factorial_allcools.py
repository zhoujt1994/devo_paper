#!/usr/bin/env python
"""Seurat-style CCA integration of two consecutive MOUSE stages with ALLCools (step 1 of methods/2_02_embryo_ot_trajectories.md).

Both stages are loaded as raw counts on all shared genes, normalised (10,000 counts per cell, log1p), genes with zero variance in
either stage are dropped, and ONE principal component analysis is run on the two stages together, so that both share the same basis.
ALLCools then finds anchors (dim_red = pca-cca) and corrects the principal components. find_anchor is run once and the correction
is written with and without row normalisation; the OT step reads the variant WITHOUT row normalisation (folder pca-cca_rnF).

The paper uses: --dim_red pca-cca, --n_components 30, --max_cc_cells 50000 for the 13 pairs up to E8.25-E8.5a and 40000 for the
6 pairs from E8.5a-E8.5b to E12.5-E13.5 (pipeline/embryo/configs/cca_pairs.tsv).

Input   $DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_<stage>.h5ad   (E8.5b: $DEVO_PAPER_WORK/embryo/e85b/)
Output  $DEVO_PAPER_WORK/embryo/ot/allcools_integrations/<dim_red><tag>_rn{T,F}/integration_<s1>_<s2>.npz
        (X_corr_1, X_corr_2: corrected components of ALL cells of each stage, in file order; n1, n2, n_anchors)
Needs   ALLCools 1.0.23 with the local change to SeuratIntegration.integrate that is described in methods/2_00_data_and_software.md (Software).
Usage   python factorial_allcools.py --pair E5.5,E6.25 --dim_red pca-cca --max_cc_cells 50000
"""
import os, sys, time, argparse
import numpy as np
import scanpy as sc
import warnings
warnings.filterwarnings('ignore')

from ALLCools.integration.seurat_class import SeuratIntegration

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

DATA_DIR = str(WORK / "embryo" / "datasets" / "mouse_data")
OUT_BASE = str(WORK / "embryo" / "ot" / "allcools_integrations")

RAW_OVERRIDES = {
    "E8.5b": str(WORK / "embryo" / "e85b" / "seurat_object_E8.5b.h5ad"),
}


def load_raw(stage):
    path = RAW_OVERRIDES.get(stage, f"{DATA_DIR}/seurat_object_{stage}.h5ad")
    return sc.read_h5ad(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True, help='e.g. E5.5,E6.25')
    ap.add_argument('--dim_red', required=True, choices=['pca-cca', 'rpca'])
    ap.add_argument('--max_cc_cells', type=int, default=50000,
                    help='cells used for CC/RPCA reduction; lower for huge pairs to avoid OOM')
    ap.add_argument('--n_components', type=int, default=30,
                    help='PCA / integration dims (paper uses 50 for late RPCA)')
    ap.add_argument('--tag', default='', help='suffix on output dir, e.g. 50d -> pca-cca50d_rnF')
    args = ap.parse_args()

    s1, s2 = args.pair.split(',')
    out_dir_T = f"{OUT_BASE}/{args.dim_red}{args.tag}_rnT"
    out_dir_F = f"{OUT_BASE}/{args.dim_red}{args.tag}_rnF"
    os.makedirs(out_dir_T, exist_ok=True)
    os.makedirs(out_dir_F, exist_ok=True)
    path_T = f"{out_dir_T}/integration_{s1}_{s2}.npz"
    path_F = f"{out_dir_F}/integration_{s1}_{s2}.npz"

    if os.path.exists(path_T) and os.path.exists(path_F):
        print(f'Both variants already exist for ({s1},{s2},{args.dim_red}); skipping.')
        return

    print(f'=== {s1} -> {s2}  dim_red={args.dim_red} ===', flush=True)
    t0 = time.time()
    a1 = load_raw(s1)
    a2 = load_raw(s2)
    shared = sorted(set(a1.var_names) & set(a2.var_names))
    a1 = a1[:, shared].copy()
    a2 = a2[:, shared].copy()
    print(f'  {s1}: {len(a1)}  {s2}: {len(a2)}  shared genes: {len(shared)}', flush=True)

    sc.pp.normalize_total(a1, target_sum=1e4); sc.pp.log1p(a1)
    sc.pp.normalize_total(a2, target_sum=1e4); sc.pp.log1p(a2)

    # zero-variance filter on the sparse matrix (a dense copy does not fit in memory for pairs of more than 200,000 cells)
    from scipy.sparse import issparse
    def col_var(X):
        if issparse(X):
            mean = np.asarray(X.mean(axis=0)).ravel()
            mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
            return mean_sq - mean**2
        return np.asarray(X).var(axis=0)
    var_mask = (col_var(a1.X) > 0) & (col_var(a2.X) > 0)
    gk = [g for g, m in zip(shared, var_mask) if m]
    a1 = a1[:, gk].copy()
    a2 = a2[:, gk].copy()
    print(f'  After zero-var filter: {len(gk)} genes', flush=True)

    # JOINT PCA on the merged adata so both datasets share the same PC basis.
    # ALLCools' integrate(key_correct='X_pca') reads adata.obsm['X_pca'] and
    # applies MNN-based correction; if the two adatas have different PCA bases
    # the correction operates in an inconsistent space.
    import anndata as _ad
    a1.obs['_dataset'] = 'a1'
    a2.obs['_dataset'] = 'a2'
    combined = _ad.concat([a1, a2])
    print(f'  Joint PCA on merged ({combined.shape}), n_comps={args.n_components}', flush=True)
    sc.tl.pca(combined, n_comps=args.n_components)
    n1 = a1.n_obs
    a1.obsm['X_pca'] = combined.obsm['X_pca'][:n1].copy()
    a2.obsm['X_pca'] = combined.obsm['X_pca'][n1:].copy()
    print(f'  Per-dim std (joint PCA): {combined.obsm["X_pca"].std(0)[:5].round(3)}', flush=True)
    del combined

    print(f'  find_anchor with dim_red={args.dim_red}', flush=True)
    integrator = SeuratIntegration()
    integrator.find_anchor(
        [a1, a2], k_local=None, key_local='X_pca', k_anchor=5, key_anchor='X',
        dim_red=args.dim_red, max_cc_cells=args.max_cc_cells, k_score=30, k_filter=200,
        scale_list=[True, True], n_components=args.n_components, n_features=200,
        alignments=[[[0], [1]]],
    )
    n_anchors = integrator.anchor[(0, 1)].shape[0]
    print(f'  Found {n_anchors} anchors  ({time.time()-t0:.1f}s)', flush=True)

    for row_norm, out_path in [(True, path_T), (False, path_F)]:
        if os.path.exists(out_path):
            print(f'  exists: {out_path}; skip', flush=True)
            continue
        print(f'  integrate row_normalize={row_norm} -> {out_path}', flush=True)
        t1 = time.time()
        corrected = integrator.integrate(
            key_correct='X_pca', row_normalize=row_norm,
            n_components=args.n_components, k_weight=100, sd=1, alignments=[[[0], [1]]],
        )
        np.savez(out_path,
                 X_corr_1=corrected[0], X_corr_2=corrected[1],
                 n1=len(a1), n2=len(a2), n_anchors=n_anchors,
                 row_normalize=row_norm, dim_red=args.dim_red)
        s = corrected[0].std()
        print(f'    saved: shape={corrected[0].shape}  std={s:.3f}  ({time.time()-t1:.1f}s)', flush=True)

    print(f'Total: {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
