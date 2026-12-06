"""Reader of the processed atlas of one stage (helper module; used by every generator that draws real cells).

load_real(stage, species) returns the expression matrix (cells x 1,925 genes, log1p of counts scaled to 10,000
per cell; the files have a single matrix `.X`), the cell-type labels in lower case, and the gene names.
This is the function `load_real` of the Tasks 1 and 2 scorer (mouse, zebrafish and human branches), so that
the baselines and the scorer read the same cells.

Input   work/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad   (mouse, zebrafish)
        work/embryo/datasets/human_data/human_embryo_processed.h5ad                (human; subset by obs['stage'])
"""
import numpy as np
import anndata as ad

from bpaths import ATLAS_DIR, atlas_h5ad

HUMAN_H5AD = ATLAS_DIR / "human_data" / "human_embryo_processed.h5ad"
_HUMAN_CACHE = {}


def load_real(stage, species='mouse'):
    """Real expression, cell-type labels, var_names for a stage of `species`."""
    if species == 'mouse':
        a = ad.read_h5ad(atlas_h5ad('mouse', stage), 'r').to_memory()
        ctcol = 'cell_type'
    elif species == 'zebrafish':
        a = ad.read_h5ad(atlas_h5ad('zebrafish', stage), 'r').to_memory()
        ctcol = 'cell_type'
    elif species == 'human':
        full = _HUMAN_CACHE.get('adata')
        if full is None:
            full = ad.read_h5ad(HUMAN_H5AD, 'r').to_memory()
            _HUMAN_CACHE['adata'] = full
        a = full[full.obs['stage'].astype(str) == stage].copy()
        ctcol = ('final_annotation' if 'final_annotation' in a.obs.columns
                 else 'annotation')
    else:
        raise ValueError(f"unknown species: {species}")
    X = a.X.toarray() if hasattr(a.X, 'toarray') else np.array(a.X)
    X = np.asarray(X, dtype=np.float32)
    ct = a.obs[ctcol].astype(str).str.lower().values
    var_names = a.var_names.values
    return X, ct, var_names
