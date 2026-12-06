#!/usr/bin/env python
"""Seurat-style CCA integration of two consecutive ZEBRAFISH or HUMAN stages with ALLCools (step 1 of methods/2_02_embryo_ot_trajectories.md).

Same procedure as factorial_allcools.py (one joint principal component analysis on the two stages, anchors with dim_red = pca-cca,
correction of 30 components without row normalisation), but the stages are loaded as the OT loader loads them: zebrafish and human
from the PROCESSED files (1,925 genes, human symbols, already log-normalised), mouse from the raw files with Ensembl identifiers
renamed to symbols. The corrected components are saved for ALL cells of each stage in file order, so that the OT step can index them
with its own subsample. In the paper this script made the 14 zebrafish pairs and the 2 human pairs; the 19 mouse pairs were made
by factorial_allcools.py.

Input   $DEVO_PAPER_WORK/embryo/datasets/{zebrafish_data,human_data,mouse_data}/...
Output  $DEVO_PAPER_WORK/embryo/ot/allcools_integrations/pca-cca_rnF/integration_<s1>_<s2>.npz
Needs   ALLCools 1.0.23 with the local change to SeuratIntegration.integrate that is described in methods/2_00_data_and_software.md (Software).
Usage   python regen_cca_species.py --species zebrafish --pair hpf3.3,hpf3.8
"""
import os, sys, json, argparse, warnings, time
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, scanpy as sc, anndata
from scipy.sparse import issparse
from ALLCools.integration.seurat_class import SeuratIntegration

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

DD = str(WORK / "embryo" / "datasets")
E85B = str(WORK / "embryo" / "e85b")
CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
OUT_DIR = str(WORK / "embryo" / "ot" / "allcools_integrations" / "pca-cca_rnF")

# Loading-relevant fields only (must mirror precompute_ot_moscot_v2_all.load_stage exactly so
# the cell order of the full data matches; the OT generator indexes X_corr with its own per-stage subsample).
SPECIES_CONFIG = {
    "mouse": {
        "raw_dir": f"{DD}/mouse_data", "processed_dir": f"{DD}/mouse_data",
        "raw_template": "seurat_object_{stage}.h5ad",
        "processed_template": "seurat_object_{stage}_processed.h5ad",
        "raw_overrides": {"E8.5b": f"{E85B}/seurat_object_E8.5b.h5ad"},
        "processed_overrides": {"E8.5b": f"{E85B}/seurat_object_E8.5b_processed.h5ad"},
        "ensembl_map": f"{CONFIGS}/ensembl_to_symbol_mouse.json",
    },
    "zebrafish": {
        "raw_dir": f"{DD}/zebrafish_data", "processed_dir": f"{DD}/zebrafish_data",
        "raw_template": "seurat_object_{stage}.h5ad",
        "processed_template": "seurat_object_{stage}_processed.h5ad",
        "raw_overrides": {}, "processed_overrides": {}, "ensembl_map": None,
    },
    "human": {
        "raw_dir": f"{DD}/human_data", "processed_dir": f"{DD}/human_data",
        "single_file": "human_embryo_processed.h5ad", "stage_column": "stage",
        "raw_overrides": {}, "processed_overrides": {}, "ensembl_map": None,
    },
}


def load_stage_full(stage, config):
    """Load ALL cells for a stage, matching v2_all.load_stage's source/order.
    Mouse: raw h5ad, ENSEMBL->symbol. Zebrafish/human: processed h5ad (1925 ortholog symbols)."""
    ensembl_map = config.get("ensembl_map")
    use_processed = (ensembl_map is None)  # same rule as v2_all
    if use_processed:
        if "single_file" in config:
            path = os.path.join(config.get("processed_dir", config["raw_dir"]), config["single_file"])
            a = sc.read_h5ad(path)
            a = a[a.obs[config["stage_column"]].astype(str) == stage].copy()
        elif stage in config.get("processed_overrides", {}):
            a = sc.read_h5ad(config["processed_overrides"][stage])
        else:
            a = sc.read_h5ad(os.path.join(config["processed_dir"],
                                          config["processed_template"].format(stage=stage)))
    else:
        if stage in config.get("raw_overrides", {}):
            a = sc.read_h5ad(config["raw_overrides"][stage])
        else:
            a = sc.read_h5ad(os.path.join(config["raw_dir"], config["raw_template"].format(stage=stage)))
        with open(ensembl_map) as f:
            m = json.load(f)
        a.var_names = pd.Index([m.get(g, g) for g in a.var_names]); a.var_names_make_unique()
    return a


def col_var(X):
    if issparse(X):
        mean = np.asarray(X.mean(0)).ravel(); return np.asarray(X.multiply(X).mean(0)).ravel() - mean**2
    return np.asarray(X).var(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--species', required=True, choices=['mouse', 'zebrafish', 'human'])
    ap.add_argument('--pair', required=True)
    ap.add_argument('--n_components', type=int, default=30)
    ap.add_argument('--max_cc_cells', type=int, default=50000)
    args = ap.parse_args()
    s1, s2 = args.pair.split(',')
    cfg = SPECIES_CONFIG[args.species]
    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/integration_{s1}_{s2}.npz"
    if os.path.exists(out):
        print(f"exists: {out}; skip"); return

    t0 = time.time()
    a1, a2 = load_stage_full(s1, cfg), load_stage_full(s2, cfg)
    shared = sorted(set(a1.var_names) & set(a2.var_names))
    a1, a2 = a1[:, shared].copy(), a2[:, shared].copy()
    print(f"{s1}:{a1.n_obs} {s2}:{a2.n_obs} shared:{len(shared)}", flush=True)

    # normalize if raw counts (processed data is already lognorm; guard like v2_all)
    for a in (a1, a2):
        X = a.X.toarray() if hasattr(a.X, 'toarray') else a.X
        if np.asarray(X).max() > 20:
            sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)

    var_mask = (col_var(a1.X) > 0) & (col_var(a2.X) > 0)
    gk = [g for g, m in zip(shared, var_mask) if m]
    a1, a2 = a1[:, gk].copy(), a2[:, gk].copy()
    print(f"after zero-var: {len(gk)} genes", flush=True)

    # joint PCA on MERGED (shared basis) -> obsm['X_pca']
    combined = anndata.concat([a1, a2])
    sc.tl.pca(combined, n_comps=args.n_components)
    n1 = a1.n_obs
    a1.obsm['X_pca'] = combined.obsm['X_pca'][:n1].copy()
    a2.obsm['X_pca'] = combined.obsm['X_pca'][n1:].copy()
    del combined

    integ = SeuratIntegration()
    integ.find_anchor([a1, a2], k_local=None, key_local='X_pca', k_anchor=5, key_anchor='X',
                      dim_red='pca-cca', max_cc_cells=args.max_cc_cells, k_score=30, k_filter=200,
                      scale_list=[True, True], n_components=args.n_components, n_features=200,
                      alignments=[[[0], [1]]])
    na = integ.anchor[(0, 1)].shape[0]
    # row_normalize=False: with the local change to ALLCools the components keep their magnitude (no projection to the unit sphere)
    corrected = integ.integrate(key_correct='X_pca', row_normalize=False,
                                n_components=args.n_components, k_weight=100, sd=1,
                                alignments=[[[0], [1]]])
    np.savez(out, X_corr_1=corrected[0], X_corr_2=corrected[1], n1=a1.n_obs, n2=a2.n_obs,
             n_anchors=na, row_normalize=False, dim_red='pca-cca', species=args.species)
    print(f"saved {out}  std={corrected[0].std():.3f} anchors={na}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
