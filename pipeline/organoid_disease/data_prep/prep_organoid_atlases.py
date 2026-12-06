#!/usr/bin/env python
"""Step 1 of methods/3_01_organoid_atlases_and_trajectories.md: processed atlas files and cell splits of the organoid atlases.

What it does
  brain (HNOCA)   subsets hnoca_cleanedmeta.h5ad to the 1,925 panel genes; adds the stage string "organoid culture day <D>"
                  (from `organoid_age_days`); splits the cells 80 / 10 / 10 (train / val / test), stratified by stage.
  gut (HEOCA)     adds the stage string (from `time2`) and the cell-type column `real_cell_type` (= `level_3`) to
                  gut_scpoli_integration.h5ad; writes one file per tissue with ALL genes of the atlas (the panel subset is taken
                  when the cells are loaded, and the `raw` slot of these files gives the full transcriptome for the OT coupling);
                  splits the cells of every tissue 80 / 10 / 10, stratified by stage.
  disease         subsets disease_atlas.h5ad to the 1,925 panel genes.
The split is `devo.utils.generate_stratified_split_indices` of the Devo package (seed 42); the split files hold cell names.

Usage
  python prep_organoid_atlases.py brain | gut | disease | all

Inputs
  DATA/organoid_disease/hnoca/hnoca_cleanedmeta.h5ad, DATA/organoid_disease/hnoca/disease_atlas.h5ad
  DATA/organoid_disease/heoca/gut_scpoli_integration.h5ad
  the gene panel filtered_genes.npy (1,925 genes; embryo pipeline), path from DEVO_GENE_LIST
Outputs (WORK/organoid_disease/atlases/)
  hnoca_cleanedmeta_processed.h5ad, splits_hnoca_cleanedmeta.npz
  gut_scpoli_integration_<tissue>_processed.h5ad, splits_gut_scpoli_integration_<tissue>.npz
  disease_atlas_processed.h5ad

The Devo package must be importable (PYTHONPATH=$DEVO_PKG). The brain atlas needs about 100 GB of memory.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA, WORK

import numpy as np
import scanpy as sc

IN = DATA / "organoid_disease"
OUT = WORK / "organoid_disease" / "atlases"
GENE_LIST = os.environ.get("DEVO_GENE_LIST", str(WORK / "embryo" / "datasets" / "filtered_genes.npy"))


def brain():
    from devo import utils
    gene_list = np.load(GENE_LIST, allow_pickle=True)
    a = sc.read_h5ad(IN / "hnoca" / "hnoca_cleanedmeta.h5ad")
    a = a[:, gene_list].copy()
    a.write(OUT / "hnoca_cleanedmeta_processed.h5ad")
    a.obs["stage"] = ["organoid culture day " + str(i) for i in a.obs["organoid_age_days"].values]
    splits = utils.generate_stratified_split_indices(a.obs)
    np.savez(OUT / "splits_hnoca_cleanedmeta.npz", **splits)
    print("brain:", a.shape, {k: len(v) for k, v in splits.items()}, flush=True)


def gut_stage(time2):
    """Stage string of a HEOCA cell. `time2` is '<D>day' for dated samples; undated samples keep 'organoid culture <value>'
    (nan, long, short, late) and are never used as a culture day."""
    s = str(time2)
    return f"organoid culture day {s[:-3]}" if s.endswith("day") and s[:-3].isdigit() else f"organoid culture {s}"


def gut():
    from devo import utils
    g = sc.read_h5ad(IN / "heoca" / "gut_scpoli_integration.h5ad")
    g.obs["stage"] = [gut_stage(i) for i in g.obs["time2"].values]
    g.obs["drug"] = "none"
    g.obs["disease"] = "healthy"
    g.obs["growth_factor"] = g.obs["level_3"].values
    g.obs["real_cell_type"] = g.obs["level_3"].values
    g.obs["species"] = "human"
    g.obs["growth_factor2"] = "unknown"
    g.obs["neigh_graph"] = "none"
    for tissue in g.obs.tissue.unique():
        sub = g[g.obs.tissue == tissue].copy()
        # the split is computed before the file is written: writing converts string columns to categoricals, which changes the
        # order of the stage groups and with it the random draws
        splits = utils.generate_stratified_split_indices(sub.obs)
        np.savez(OUT / f"splits_gut_scpoli_integration_{tissue}.npz", **splits)
        sub.write(OUT / f"gut_scpoli_integration_{tissue}_processed.h5ad")
        print("gut:", tissue, sub.shape, {k: len(v) for k, v in splits.items()}, flush=True)


def disease():
    gene_list = np.load(GENE_LIST, allow_pickle=True)
    a = sc.read_h5ad(IN / "hnoca" / "disease_atlas.h5ad")
    a = a[:, gene_list].copy()
    a.write(OUT / "disease_atlas_processed.h5ad")
    print("disease:", a.shape, flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("brain", brain), ("gut", gut), ("disease", disease)):
        if what in (name, "all"):
            fn()
