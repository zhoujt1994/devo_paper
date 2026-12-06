#!/usr/bin/env python
"""Process mouse E8.5b into the 1,925-gene panel, as the package notebook does for the other stages
(step 2 of methods/2_01_embryo_atlases_and_gene_panel.md).

Ensembl identifiers are mapped to mouse symbols (mygene, through devo.preprocess_utils) and then to human ortholog symbols
(HOM_AllOrganism.rpt). Genes that map to the same human symbol are merged, the matrix is restricted to the panel, normalised to
10,000 counts per cell and log1p transformed. Panel genes that are absent are added as zero columns, in panel order.
The gene filter is applied before the merge only to save memory.

Input   $DEVO_PAPER_WORK/embryo/e85b/seurat_object_E8.5b.h5ad   raw counts, cells x genes (Ensembl), obs = cell metadata.
                                                                  Built from the four files of step 2 of methods/2_01_embryo_atlases_and_gene_panel.md (see its Notes).
        $DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_E3.5.h5ad   (only its gene identifiers, for the symbol map)
        $DEVO_PAPER_WORK/embryo/datasets/{mouse_genes.csv, HOM_AllOrganism.rpt, filtered_genes.npy}   (step 2 of methods/2_01_embryo_atlases_and_gene_panel.md)
Output  $DEVO_PAPER_WORK/embryo/e85b/seurat_object_E8.5b_processed.h5ad
Needs   the Devo package on the path (DEVO_PKG) and network access for the mygene query.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

DS = str(WORK / "embryo" / "datasets")          # the `datasets` folder of the package notebooks (steps 1 to 4 of methods/2_01_embryo_atlases_and_gene_panel.md and step 1 of methods/2_03_embryo_conditions_and_training_data.md)
E85B = str(WORK / "embryo" / "e85b")
sys.path.insert(0, os.environ["DEVO_PKG"])

import numpy as np
import pandas as pd
import scanpy as sc
from devo import preprocess_utils

print("Building ENSEMBL to symbol mapping...", flush=True)
mouse_symbols = preprocess_utils.ensembl_to_gene_symbol(
    f'{DS}/mouse_data/seurat_object_E3.5.h5ad',
    'mouse'
)
print(f"Mapping: {len(mouse_symbols)} entries", flush=True)

print("Building mouse to human ortholog mapping...", flush=True)
mouse_genes = pd.read_csv(f'{DS}/mouse_genes.csv',
                          index_col=0, header=None)
file_path = f"{DS}/HOM_AllOrganism.rpt"
mouse_to_human = preprocess_utils.map_species_to_human(
    file_path, np.array(mouse_genes.index).flatten(), 'mouse, laboratory'
)
mouse_to_human_dict = mouse_to_human.set_index('Species Gene')['Human Gene'].to_dict()
print(f"Ortholog mapping: {len(mouse_to_human_dict)} entries", flush=True)

print("Processing E8.5b...", flush=True)
data_ = sc.read_h5ad(f'{E85B}/seurat_object_E8.5b.h5ad')
print(f"Raw: {data_.shape}", flush=True)

# Map ENSEMBL to symbol to human
data_.var_names = data_.var_names.map(mouse_symbols)
human_names = [mouse_to_human_dict.get(gene, 'NA') for gene in data_.var_names]
data_.var_names = pd.Index(human_names)

# Filter to only genes in filtered_genes BEFORE merge (memory optimization)
# This avoids converting the full 154k x 24k matrix to dense
filtered_genes = np.load(f'{DS}/filtered_genes.npy',
                         allow_pickle=True)
keep_mask = data_.var_names.isin(filtered_genes)
print(f"Genes matching filtered_genes: {keep_mask.sum()}", flush=True)
data_ = data_[:, keep_mask].copy()
print(f"After pre-filter: {data_.shape}", flush=True)

# Now merge duplicates on the small matrix (~154k x ~2k)
data_ = preprocess_utils.merge_duplicate_genes(data_)
print(f"After merge: {data_.shape}", flush=True)

available = [g for g in filtered_genes if g in data_.var_names]
missing = [g for g in filtered_genes if g not in data_.var_names]
print(f"Available: {len(available)}/{len(filtered_genes)}, Missing: {len(missing)}", flush=True)
if missing:
    print(f"  First 10 missing: {missing[:10]}", flush=True)

# Subset to available, then add zero columns for missing
data_ = data_[:, available].copy()

sc.pp.normalize_total(data_, target_sum=1e4)
sc.pp.log1p(data_)

# Add missing genes as zeros and reorder to match filtered_genes
if missing:
    import scipy.sparse as sp
    zeros = np.zeros((data_.shape[0], len(missing)), dtype=np.float32)
    X_existing = data_.X if not sp.issparse(data_.X) else data_.X.toarray()
    X_full = np.zeros((data_.shape[0], len(filtered_genes)), dtype=np.float32)
    gene_to_idx = {g: i for i, g in enumerate(filtered_genes)}
    for i, g in enumerate(available):
        X_full[:, gene_to_idx[g]] = X_existing[:, i] if X_existing.ndim > 1 else X_existing[:, i]
    data_ = sc.AnnData(X=X_full, obs=data_.obs.copy(),
                       var=pd.DataFrame(index=filtered_genes))
print(f"Final shape: {data_.shape}", flush=True)

print(f"X range: {data_.X.min():.3f} to {data_.X.max():.3f}", flush=True)

out_path = f"{E85B}/seurat_object_E8.5b_processed.h5ad"
if hasattr(data_, 'raw'):
    del data_.raw
data_.write(out_path)
print(f"Saved to {out_path}", flush=True)
print(f"Cells: {data_.shape[0]}, Genes: {data_.shape[1]}, Cell types: {data_.obs['cell_type'].nunique()}", flush=True)
