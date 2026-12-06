#!/usr/bin/env python
"""Reference for the cell-type assignment of generated cells, one (species, stage) per call (step 2 of methods/2_06_expression_change_scores.md).

All real cells of the stage are standardized per gene (StandardScaler), reduced by PCA (100 components, random_state 0), and
the number of significant components is taken from ALLCools `significant_pc_test` (p_cutoff 0.1; at least 2). A pynndescent
index (15 neighbours, euclidean, random_state 0) is built on the significant components. The scorer of Tasks 1 and 2
projects generated cells through the scaler and the PCA and takes the majority label of the 15 nearest real cells.

A stage is skipped (no file; the scorer then uses nearest neighbours in the 1,925-gene space) by the rule of the script
that made the stored references of that species:
    mouse      fewer than 2 cell types with at least 30 cells, or fewer than 60 cells in those types
               (in the mouse chain this skips E3.5 and E4.5)
    zebrafish  fewer than 60 cells or fewer than 2 cell types (in the zebrafish chain this skips hpf3.3)
    organoid   the zebrafish rule (same original script). Used by pipeline/organoid_disease/ (step 1 of
               methods/3_04_organoid_benchmark_scores_and_composition.md) with the stage
               "<study>_d<day>"; the real cells are read by analyze_comprehensive.load_real(stage, 'organoid'), with
               DEVO_ORG_REAL_BASIS as set by the caller.

Inputs:  eval_paths.ATLAS/<species>_data/seurat_object_<stage>_processed.h5ad
Outputs: eval_paths.CT_PCA_CACHE/<species>_<stage>.joblib
         {scaler, pca, n_sig, max_value, k, knn, real_ct, space, species, stage, n_ref_cells}

    python build_ct_pca_cache.py mouse E8.25
    python build_ct_pca_cache.py zebrafish hpf11
    python build_ct_pca_cache.py organoid brain_tre_d30

resources used: 8 CPUs, 32 GB (mouse) or 48 GB (zebrafish) and 2 h requested in the original runs (not measured).
Rebuilding mouse E8.25 (15,935 cells) and zebrafish hpf11 (1,614 cells) took less than 2 minutes together.
"""
import os
import sys
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
from ALLCools.clustering import significant_pc_test
from pynndescent import NNDescent
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402
from analyze_comprehensive import load_real  # noqa: E402

MIN_CELLS, K = 30, 15


def main():
    sp, stage = sys.argv[1], sys.argv[2]
    cache = str(P.mkdir(P.CT_PCA_CACHE))
    X, ct, _ = load_real(stage, sp)                       # all real cells; labels in lower case
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    ct = np.char.lower(np.asarray(ct).astype(str))
    print(f'=== {sp} {stage}: {X.shape[0]} cells, {X.shape[1]} genes, {len(set(ct))} cell types ===', flush=True)
    if sp == 'mouse':
        keep = np.array([c for c in set(ct) if (ct == c).sum() >= MIN_CELLS])
        n_valid = int(np.isin(ct, keep).sum())
        skip = len(keep) < 2 or n_valid < 60
    else:
        skip = X.shape[0] < 60 or len(set(ct)) < 2
    if skip:
        print('  too few cells or cell types: no reference is written for this stage', flush=True)
        return

    scaler = StandardScaler().fit(X)
    kpc = min(100, X.shape[0] - 1, X.shape[1] - 1)
    pca = PCA(n_components=kpc, random_state=0).fit(scaler.transform(X))
    PC = pca.transform(scaler.transform(X)).astype(np.float32)
    _a = ad.AnnData(np.zeros((PC.shape[0], 1), dtype=np.float32))
    _a.obsm['X_pca'] = PC
    n_sig = int(max(2, min(significant_pc_test(_a, p_cutoff=0.1, update=False), kpc)))
    real_pc = np.ascontiguousarray(PC[:, :n_sig])
    knn = NNDescent(real_pc, n_neighbors=K, metric='euclidean', random_state=0, n_jobs=-1)
    knn.prepare()
    out = os.path.join(cache, f'{sp}_{stage}.joblib')
    joblib.dump(dict(scaler=scaler, pca=pca, n_sig=n_sig, max_value=10.0, k=K, knn=knn,
                     real_ct=ct, space='zscore->PCA', species=sp, stage=stage,
                     n_ref_cells=int(X.shape[0])), out, compress=3)
    print(f'  saved {out} (n_sig={n_sig}, reference cells={X.shape[0]})', flush=True)


if __name__ == '__main__':
    main()
