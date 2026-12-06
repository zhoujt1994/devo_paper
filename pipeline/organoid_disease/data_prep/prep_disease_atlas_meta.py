#!/usr/bin/env python
"""Cell table of the disease organoid atlas (step 1 of methods/3_05_glioblastoma_organoids.md).

Reads the processed disease atlas (the downloaded atlas subset to the 1,925 panel genes), adds the conditioning columns that
the Devo data builders use, renames the disease labels to their display names, and writes the cell table as one CSV file.
`disease2` keeps the original label (with `control` and `nan` set to `healthy`); `disease` holds the display name.

Input    $DEVO_PAPER_WORK/organoid_disease/atlases/disease_atlas_processed.h5ad
Output   $DEVO_PAPER_WORK/organoid_disease/atlases/disease_atlas_meta.csv   (409,277 rows; first column = cell name)

    python pipeline/organoid_disease/data_prep/prep_disease_atlas_meta.py
"""
import sys
from pathlib import Path

import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

A = WORK / "organoid_disease" / "atlases"
disease_atlas = sc.read_h5ad(A / "disease_atlas_processed.h5ad", backed="r")
obs = disease_atlas.obs.copy()
obs["stage"] = "organoid culture long"
obs["disease"] = obs["disease"].replace("control", "healthy")
obs["disease"] = obs["disease"].replace("nan", "healthy")
obs["drug"] = "none"
obs["growth_factor"] = obs["annot_level_2_plus"].values
obs["growth_factor2"] = "unknown"
obs["real_cell_type"] = obs["annot_level_2_plus"].values
obs["species"] = "human"
obs["neigh_graph"] = "none"
obs["disease2"] = obs["disease"].copy()
obs["disease"] = obs["disease2"].map({
    "healthy": "healthy",
    "schizophrenia": "Schizophrenia",
    "myotonic_dystrophy": "Myotonic dystrophy",
    "neuronal_heterotopia": "Neuronal heterotopia",
    "microcephaly": "Microcephaly",
    "AD": "Alzheimer’s diseases",
    "fragile_x": "Fragile-X syndrome",
    "ASD": "Autism spectrum disorder",
    "ALS/FTD": "Amyotrophic Lateral Sclerosis",
    "corrected": "corrected",
    "glioblastoma": "Glioblastoma",
    "pitt_hopkins": "Pitt-hopkins syndrome",
})
obs.to_csv(A / "disease_atlas_meta.csv")
print(f"PREP_DISEASE_META_DONE {len(obs)} cells")
