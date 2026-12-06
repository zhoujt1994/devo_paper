#!/usr/bin/env python
"""Figure 2I (step 4 of methods/2_17_steering.md): mean expression of real E8.5a cells for the nine fates of the steering test.

Reads the processed mouse atlas at E8.5a (log-normalised expression, 1,925 genes with human symbols) and
writes, for each fate, (i) the mean over the cells of that fate and (ii) the mean over the cells of the
other eight fates. The plotting script selects the marker genes from these two tables.

Input   large_data/embryo_main/seurat_object_E8.5a_processed.h5ad   (not in the repository)
Output  source_data/embryo/fig2i_real_E8.5a_fate_means.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import SRC, LARGE

import numpy as np
import anndata

FULL9 = ["hindbrain", "forebrain/midbrain", "spinal cord", "first heart field",
         "second heart field", "paraxial mesoderm b", "primitive erythroid cells",
         "endothelium", "gut"]

real = anndata.read_h5ad(LARGE / "embryo_main" / "seurat_object_E8.5a_processed.h5ad")
rct = real.obs["cell_type"].astype(str).str.lower().values
rX = (real.X.toarray() if hasattr(real.X, "toarray") else np.asarray(real.X)).astype(np.float32)
pmask = np.isin(rct, FULL9)
fate_mean = np.stack([rX[rct == f].mean(0) for f in FULL9])
other_mean = np.stack([rX[pmask & (rct != f)].mean(0) for f in FULL9])
n_cells = np.array([(rct == f).sum() for f in FULL9])
dst = SRC / "embryo" / "fig2i_real_E8.5a_fate_means.npz"
np.savez_compressed(dst, fates=np.array(FULL9), genes=real.var_names.values.astype(str),
                    fate_mean=fate_mean, other_mean=other_mean, n_cells=n_cells)
print("saved", dst, fate_mean.shape, dict(zip(FULL9, n_cells)))
