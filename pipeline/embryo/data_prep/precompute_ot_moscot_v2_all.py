#!/usr/bin/env python
"""Shared definitions of the OT step: stage lists per species, the loader of a stage pair, and the per-pair tau_a values
(module of step 2 of methods/2_02_embryo_ot_trajectories.md; imported by precompute_ot_corrected.py as `base`).

SPECIES_CONFIG   per species: the stages that are coupled (`ot_stages`, consecutive pairs), their times, the stages that are
                 training frames (`training_stages`, all others are tagged held out) and the text label of every training stage.
                 Mouse E13.5 is appended to `ot_stages` by precompute_ot_corrected.py.
load_pair_with_integration   loads two consecutive stages, takes the per-stage subsample of at most 20,000 cells, and attaches
                 the CCA-corrected components of step 1 of methods/2_02_embryo_ot_trajectories.md as obsm['X_pcaS'].
TAU_A_REF        tau_a of every mouse pair (values of the reference notebook of the moscot mouse embryo analysis, matched to
                 this stage order); pairs that are not listed (E12.5-E13.5, zebrafish, human) use 0.95 in the solver.
"""

import os
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import numpy as np
import pandas as pd
import scanpy as sc
import anndata

DS = str(WORK / "embryo" / "datasets")            # the `datasets` folder of the package notebooks (steps 1 to 4 of methods/2_01_embryo_atlases_and_gene_panel.md and step 1 of methods/2_03_embryo_conditions_and_training_data.md)
E85B = str(WORK / "embryo" / "e85b")              # mouse E8.5b (step 2 of methods/2_01_embryo_atlases_and_gene_panel.md)
CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
GENE_LIST_PATH = f"{DS}/filtered_genes.npy"
INTEGRATION_DIR = str(WORK / "embryo" / "ot" / "allcools_integrations" / "pca-cca_rnF")

HELD_OUT_CTS = {"first heart field", "forebrain/midbrain", "hindbrain"}  # mouse only

TAU_A_REF = {
    ('E3.5',  'E4.5'):  0.99,
    ('E4.5',  'E5.25'): 0.98,
    ('E5.25', 'E5.5'):  0.99,
    ('E5.5',  'E6.25'): 0.92,
    ('E6.25', 'E6.5'):  0.985,
    ('E6.5',  'E6.75'): 0.9,
    ('E6.75', 'E7.0'):  0.3,
    ('E7.0',  'E7.25'): 0.65,
    ('E7.25', 'E7.5'):  0.9,
    ('E7.5',  'E7.75'): 0.82,
    ('E7.75', 'E8.0'):  0.93,
    ('E8.0',  'E8.25'): 0.996,
    ('E8.25', 'E8.5a'): 0.96,
    ('E8.5a', 'E8.5b'): 0.99,
    ('E8.5b', 'E9.5'):  0.98,
    ('E9.5',  'E10.5'): 0.68,
    ('E10.5', 'E11.5'): 0.8,
    ('E11.5', 'E12.5'): 0.9,
}

SPECIES_CONFIG = {
    "mouse": {
        "raw_dir": f"{DS}/mouse_data",
        "processed_dir": f"{DS}/mouse_data",
        "raw_template": "seurat_object_{stage}.h5ad",
        "processed_template": "seurat_object_{stage}_processed.h5ad",
        "ot_stages": [
            "E3.5", "E4.5", "E5.25", "E5.5", "E6.25", "E6.5", "E6.75",
            "E7.0", "E7.25", "E7.5", "E7.75", "E8.0", "E8.25", "E8.5a",
            "E8.5b", "E9.5", "E10.5", "E11.5", "E12.5",
        ],
        "stage_times": {
            "E3.5": 3.5, "E4.5": 4.5, "E5.25": 5.25, "E5.5": 5.5,
            "E6.25": 6.25, "E6.5": 6.5, "E6.75": 6.75, "E7.0": 7.0,
            "E7.25": 7.25, "E7.5": 7.5, "E7.75": 7.75, "E8.0": 8.0,
            "E8.25": 8.25, "E8.5a": 8.5, "E8.5b": 8.55, "E9.5": 9.5,
            "E10.5": 10.5, "E11.5": 11.5, "E12.5": 12.5,
        },
        "training_stages": [
            "E3.5", "E4.5", "E5.5", "E6.25", "E6.5",
            "E7.0", "E7.25", "E7.5", "E8.0",
            "E9.5", "E10.5", "E11.5", "E12.5",
        ],
        "training_labels": [
            "embryonic day 3.5", "embryonic day 4.5", "embryonic day 5.5",
            "embryonic day 6.25", "embryonic day 6.5", "embryonic day 7",
            "embryonic day 7.25", "embryonic day 7.5", "embryonic day 8",
            "embryonic day 9.5", "embryonic day 10.5", "embryonic day 11.5",
            "embryonic day 12.5",
        ],
        "species_label": "mouse",
        "raw_overrides": {
            "E8.5b": f"{E85B}/seurat_object_E8.5b.h5ad",
        },
        "processed_overrides": {
            "E8.5b": f"{E85B}/seurat_object_E8.5b_processed.h5ad",
        },
        "ensembl_map": f"{CONFIGS}/ensembl_to_symbol_mouse.json",
        "held_out_cts": HELD_OUT_CTS,
    },
    "zebrafish": {
        "raw_dir": f"{DS}/zebrafish_data",
        "processed_dir": f"{DS}/zebrafish_data",
        "raw_template": "seurat_object_{stage}.h5ad",
        "processed_template": "seurat_object_{stage}_processed.h5ad",
        "ot_stages": [
            "hpf3.3", "hpf3.8", "hpf4.3", "hpf4.8", "hpf5.3", "hpf6",
            "hpf7", "hpf8", "hpf9", "hpf10", "hpf11", "hpf12",
            "hpf14", "hpf18", "hpf24",
        ],
        "stage_times": {
            "hpf3.3": 3.3, "hpf3.8": 3.8, "hpf4.3": 4.3, "hpf4.8": 4.8,
            "hpf5.3": 5.3, "hpf6": 6.0, "hpf7": 7.0, "hpf8": 8.0,
            "hpf9": 9.0, "hpf10": 10.0, "hpf11": 11.0, "hpf12": 12.0,
            "hpf14": 14.0, "hpf18": 18.0, "hpf24": 24.0,
        },
        "training_stages": [
            "hpf3.3", "hpf3.8", "hpf4.3", "hpf5.3", "hpf6",
            "hpf9", "hpf10", "hpf14", "hpf18", "hpf24",
        ],
        "training_labels": [
            "hours postfertilization 3.3", "hours postfertilization 3.8",
            "hours postfertilization 4.3", "hours postfertilization 5.3",
            "hours postfertilization 6", "hours postfertilization 9",
            "hours postfertilization 10", "hours postfertilization 14",
            "hours postfertilization 18", "hours postfertilization 24",
        ],
        "species_label": "zebrafish",
        "raw_overrides": {},
        "processed_overrides": {},
        "ensembl_map": None,
        "held_out_cts": set(),
    },
    "human": {
        "raw_dir": f"{DS}/human_data",
        "processed_dir": f"{DS}/human_data",
        "ot_stages": ["CS12", "CS13-14", "CS15-16"],
        "stage_times": {"CS12": 12.0, "CS13-14": 13.5, "CS15-16": 15.5},
        "training_stages": ["CS12", "CS13-14", "CS15-16"],
        "training_labels": [
            "carnegie stage 12", "carnegie stage 13-14", "carnegie stage 15-16",
        ],
        "species_label": "human",
        "single_file": "human_embryo_processed.h5ad",
        "stage_column": "stage",
        "raw_overrides": {},
        "processed_overrides": {},
        "ensembl_map": None,
        "held_out_cts": set(),
    },
}


def _get_ct_col(obs):
    for col in ["cell_type", "real_cell_type", "cell_state", "celltype",
                "final_annotation", "annotation"]:
        if col in obs.columns:
            return col
    return None


def deterministic_stage_subsample(stage, n, max_cells):
    """Per-STAGE deterministic subsample indices (sorted) seeded by the stage name.
    The SAME stage always returns the SAME indices (independent of source/target role),
    so a stage's cells are consistent across both of its couplings and the trajectory
    writer can emit the exact cells the coupling indexes. Returns arange(n) if n<=max."""
    import hashlib
    if n <= max_cells:
        return np.arange(n)
    sd = int(hashlib.md5(stage.encode()).hexdigest()[:8], 16)
    return np.sort(np.random.default_rng(sd).choice(n, max_cells, replace=False))


def load_pair_with_integration(stage1, stage2, config, max_cells_ot=20000,
                               deterministic_stage_idx=False):
    """Load a timepoint pair with Seurat CCA integrated PCA.

    For mouse: loads raw data (ENSEMBL), renames to symbols via ensembl_map.
    For zebrafish/human: loads the processed data (1,925 genes, human ortholog symbols).
    CCA embeddings loaded from pre-computed npz files in all cases.
    """
    int_path = f"{INTEGRATION_DIR}/integration_{stage1}_{stage2}.npz"

    # Load ENSEMBL→symbol mapping if available (mouse)
    ensembl_to_sym = None
    if config.get("ensembl_map"):
        with open(config["ensembl_map"]) as f:
            ensembl_to_sym = json.load(f)

    def load_stage(stage, use_processed=False):
        """Load data for a stage. If use_processed, load the processed (symbol-named) version."""
        if use_processed:
            # Load processed data with human ortholog gene symbols
            if stage in config.get("processed_overrides", {}):
                path = config["processed_overrides"][stage]
            elif "single_file" in config:
                path = os.path.join(config.get("processed_dir", config["raw_dir"]),
                                    config["single_file"])
            else:
                path = os.path.join(config["processed_dir"],
                                    config.get("processed_template", "").format(stage=stage))
            a = sc.read_h5ad(path)
            if "single_file" in config:
                mask = a.obs[config["stage_column"]].astype(str) == stage
                a = a[mask].copy()
            return a

        # Load raw data
        if stage in config.get("raw_overrides", {}):
            path = config["raw_overrides"][stage]
            a = sc.read_h5ad(path)
        elif "single_file" in config:
            path = os.path.join(config["raw_dir"], config["single_file"])
            a = sc.read_h5ad(path)
            mask = a.obs[config["stage_column"]].astype(str) == stage
            a = a[mask].copy()
        else:
            path = os.path.join(config["raw_dir"], config["raw_template"].format(stage=stage))
            a = sc.read_h5ad(path)

        # Rename ENSEMBL→symbol if mapping available (mouse)
        if ensembl_to_sym is not None:
            new_names = [ensembl_to_sym.get(g, g) for g in a.var_names]
            a.var_names = pd.Index(new_names)
            a.var_names_make_unique()
        return a

    # For mouse: use raw data renamed to symbols (all ~20k genes)
    # For zebrafish/human: use processed data (1925 human ortholog genes)
    use_processed = (ensembl_to_sym is None)

    a1 = load_stage(stage1, use_processed=use_processed)
    a2 = load_stage(stage2, use_processed=use_processed)

    ct_col1 = _get_ct_col(a1.obs)
    ct_col2 = _get_ct_col(a2.obs)
    ct1 = a1.obs[ct_col1].astype(str).str.lower().values
    ct2 = a2.obs[ct_col2].astype(str).str.lower().values

    # Shared genes
    shared = sorted(set(a1.var_names) & set(a2.var_names))
    a1 = a1[:, shared]
    a2 = a2[:, shared]

    # Subsample for OT solve
    n1, n2 = len(a1), len(a2)
    if deterministic_stage_idx:
        # Per-STAGE deterministic subsample (see deterministic_stage_subsample): the same
        # stage yields the SAME cells as source or target and across both couplings, so the
        # trajectory writer can emit the exact cells the coupling indexes (raw & processed
        # h5ads share cell order) -- otherwise subsampled (late) stages get mis-indexed
        # cells.
        idx1 = deterministic_stage_subsample(stage1, n1, max_cells_ot)
        idx2 = deterministic_stage_subsample(stage2, n2, max_cells_ot)
    else:
        np.random.seed(42)
        idx1 = np.random.choice(n1, min(n1, max_cells_ot), replace=False) if n1 > max_cells_ot else np.arange(n1)
        idx2 = np.random.choice(n2, min(n2, max_cells_ot), replace=False) if n2 > max_cells_ot else np.arange(n2)
    a1 = a1[idx1].copy()
    a2 = a2[idx2].copy()

    a1.obs['cell_type_lower'] = pd.Categorical(ct1[idx1])
    a2.obs['cell_type_lower'] = pd.Categorical(ct2[idx2])
    a1.obs['day'] = config["stage_times"][stage1]
    a2.obs['day'] = config["stage_times"][stage2]
    a1.obs['stage_name'] = stage1
    a2.obs['stage_name'] = stage2
    a1.obs_names = [f"{stage1}_{i}" for i in range(len(a1))]
    a2.obs_names = [f"{stage2}_{i}" for i in range(len(a2))]

    combined = anndata.concat([a1, a2])
    combined.obs_names_make_unique()
    del a1, a2

    # Normalize if not already
    X_dense = combined.X.toarray() if hasattr(combined.X, 'toarray') else combined.X
    if X_dense.max() > 20:  # raw counts, need normalization
        sc.pp.normalize_total(combined, target_sum=1e4)
        sc.pp.log1p(combined)

    # Clear .raw (may have ENSEMBL IDs, confuses score_genes)
    if combined.raw is not None:
        del combined.raw

    # Load CCA-corrected embeddings
    if os.path.exists(int_path):
        print(f"    Loading Seurat CCA: {int_path}", flush=True)
        int_data = np.load(int_path)
        X_corr_1 = int_data['X_corr_1'][idx1]
        X_corr_2 = int_data['X_corr_2'][idx2]
        combined.obsm['X_pcaS'] = np.vstack([X_corr_1, X_corr_2]).astype(np.float32)
    else:
        print(f"    No CCA found, using joint PCA", flush=True)
        sc.pp.highly_variable_genes(combined, n_top_genes=2000, flavor='seurat')
        sc.tl.pca(combined, n_comps=30)
        combined.obsm['X_pcaS'] = combined.obsm['X_pca']

    return combined
