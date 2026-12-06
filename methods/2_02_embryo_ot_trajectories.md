<!-- nav -->
[Contents](README.md) | Previous: [Embryo atlases: preprocessing and gene panel](2_01_embryo_atlases_and_gene_panel.md) | Next: [Embryo model: condition tables and training data](2_03_embryo_conditions_and_training_data.md)
# Embryo atlases: optimal-transport trajectories

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** 2A (schematic)

A training example of the embryo model is a developmental path, not a single cell. This page links the cells of consecutive stages by unbalanced optimal transport and samples these links as chains that run across all stages of a species. The input is the set of stage files of [Embryo atlases: preprocessing and gene panel](2_01_embryo_atlases_and_gene_panel.md) (steps 1 and 2). Step 1 integrates every pair of consecutive stages, so that both stages have comparable principal components. Step 2 solves one transport problem per pair on these components and writes one trajectory zarr store per species. The zarr stores serve training ([Embryo model: training](2_04_embryo_training.md)), the comparison methods (pages 2_07 to 2_11) and the reference of the cell-type transition tasks ([Cell-type transitions](2_15_celltype_transitions.md)).

## Step 1. Integrate consecutive stages by CCA

The launcher runs one integration per consecutive stage pair of [`cca_pairs.tsv`](../pipeline/embryo/configs/cca_pairs.tsv): 19 mouse, 14 zebrafish and 2 human pairs. For a pair, both stages are normalised, one principal component analysis with 30 components is run on the two stages together, and ALLCools `SeuratIntegration` finds anchors by canonical correlation analysis and corrects the components of both stages, with `row_normalize=False` (this needs the local change to ALLCools that [data and software](2_00_data_and_software.md) describes). Mouse pairs use `factorial_allcools.py`: raw counts, all shared genes, at most 50,000 cells in the CCA for the 13 pairs up to E8.25 to E8.5a and 40,000 for the 6 later pairs. Zebrafish and human pairs use `regen_cca_species.py`: processed files with 1,925 genes, at most 50,000 cells. The components are saved for all cells of both stages.

```bash
bash pipeline/embryo/data_prep/run_cca_integrations.sh        # all 35 pairs
bash pipeline/embryo/data_prep/run_cca_integrations.sh 7      # only the pair in row 7 of the pair table
```

- **Inputs:** raw mouse stage files and `$DEVO_PAPER_WORK/embryo/e85b/` (mouse); processed zebrafish and human files; all below `$DEVO_PAPER_WORK/embryo/datasets/`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/ot/allcools_integrations/pca-cca_rnF/integration_<s1>_<s2>.npz` (35 files: `X_corr_1`, `X_corr_2`, cell numbers, number of anchors)
- **Scripts:** [`pipeline/embryo/data_prep/run_cca_integrations.sh`](../pipeline/embryo/data_prep/run_cca_integrations.sh), [`pipeline/embryo/data_prep/factorial_allcools.py`](../pipeline/embryo/data_prep/factorial_allcools.py), [`pipeline/embryo/data_prep/regen_cca_species.py`](../pipeline/embryo/data_prep/regen_cca_species.py), [`pipeline/embryo/configs/cca_pairs.tsv`](../pipeline/embryo/configs/cca_pairs.tsv), [`pipeline/embryo/configs/ensembl_to_symbol_mouse.json`](../pipeline/embryo/configs/ensembl_to_symbol_mouse.json)
- **Resources:** 8 CPUs, 128 GB requested; 22 s to 189 s per mouse pair up to E8.25 to E8.5a, 492 s to 3,413 s per later mouse pair, less than 10 min per zebrafish or human pair

## Step 2. Solve the transport problems and sample the trajectories

`run_ot_alltime.sh` calls `precompute_ot_corrected.py` once per species; stage lists, the pair loader and the per-pair parameters are in the module `precompute_ot_moscot_v2_all.py`. At most 20,000 cells per stage are used (a subsample that is fixed by the stage name). For every consecutive pair a moscot `TemporalProblem` is solved on the components of step 1: uniform marginals, epsilon 0.005, tau_b 0.99995, and tau_a per pair (18 mouse pairs between 0.3 and 0.996, listed in the module; 0.95 for E12.5 to E13.5 and for every zebrafish and human pair). The solver is low rank (2,000) when the smaller stage has more than 2,500 cells. The coupling is row-normalised. 400,000 trajectories per species are sampled: a start cell is drawn, then one descendant per pair (generator seed 42).

The zarr store holds, per trajectory and stage, the processed expression vector (float32, log1p of counts per 10,000), the stage, species and cell type labels, a cell type condition (`growth_factor`: the cell type for the first 200,000 trajectories, `unknown` for the other 200,000) and a `split` tag per stage. All stages and all cell types are written. The held-out stages carry the tag `heldout`. The data loader removes them, mouse E8.5b and the three withheld mouse cell types (target side) at training time.

```bash
bash pipeline/embryo/data_prep/run_ot_alltime.sh
```

- **Inputs:** the 35 integrations of step 1; the processed stage files; `$DEVO_PAPER_WORK/embryo/datasets/filtered_genes.npy`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr` (mouse 20 stages, zebrafish 15, human 3; 400,000 trajectories each, chunks of 64 trajectories)
- **Scripts:** [`pipeline/embryo/data_prep/run_ot_alltime.sh`](../pipeline/embryo/data_prep/run_ot_alltime.sh), [`pipeline/embryo/data_prep/precompute_ot_corrected.py`](../pipeline/embryo/data_prep/precompute_ot_corrected.py), [`pipeline/embryo/data_prep/precompute_ot_moscot_v2_all.py`](../pipeline/embryo/data_prep/precompute_ot_moscot_v2_all.py)
- **Resources:** 1 GPU, 8 CPUs, 128 GB requested; 64 min for the three species

## Notes

- Step 1 uses two Python environments (one for mouse, one for zebrafish and human), and step 2 uses a third one with moscot and JAX; the versions are in [data and software](2_00_data_and_software.md).
- The mouse script of step 1 also writes a row-normalised variant to `pca-cca_rnT/`. No later step reads it.
- The transport problems of step 2 were solved on a GPU.
<!-- nav -->
[Contents](README.md) | Previous: [Embryo atlases: preprocessing and gene panel](2_01_embryo_atlases_and_gene_panel.md) | Next: [Embryo model: condition tables and training data](2_03_embryo_conditions_and_training_data.md)
