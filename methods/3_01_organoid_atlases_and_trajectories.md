<!-- nav -->
[Contents](README.md) | Previous: [Organoids and disease: data and software](3_00_data_and_software.md) | Next: [Organoid benchmark: Devo models and their predictions](3_02_organoid_benchmark_devo.md)
# Organoid atlases: preprocessing and trajectories within a study

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "To evaluate prediction in organoids, we used two published integrated atlases of human organoids ..."  
**Figures:** S9A

The paper asks whether a model can predict the development of an organoid study that it has not seen. This page prepares
the data for that test. The inputs are the downloaded atlases that are listed in
[data and software](3_00_data_and_software.md). Step 1 writes the processed atlas files. Steps 2 and 3 build, for each of the
24 studies, trajectories of cells over all culture days of the study: a CCA of consecutive days, then optimal transport
between them. The trajectory zarr of a study is the training input of every model of the benchmark
([Devo](3_02_organoid_benchmark_devo.md), [STATE and CellFlow](3_03_organoid_benchmark_comparison_methods.md)) and of the
organoid model of the [glioblastoma page](3_05_glioblastoma_organoids.md). Figure S9A (UMAP of the organoid atlases, by organ
and by culture day) has no code in this repository.

## Step 1. Write the processed atlas files and the cell splits

The script subsets the HNOCA brain atlas and the disease atlas to the 1,925 panel genes and adds the stage string
`organoid culture day <D>`. For the HEOCA atlas it writes one file per tissue with all genes; the panel subset is taken when
the cells are loaded, and the `raw` slot gives the full transcriptome for the coupling of step 2. The cells of the brain
atlas and of every HEOCA tissue are split 80 / 10 / 10 (train / val / test), stratified by stage, with
`devo.utils.generate_stratified_split_indices` of the Devo package (seed 42). Studies, culture days and folds are not defined
here: they are the registry in `modules/organoid_common.py`. The processed files are not the model input; the loaders apply
the scale conversion that [data and software](3_00_data_and_software.md) describes.

```bash
PYTHONPATH=$DEVO_PKG python pipeline/organoid_disease/data_prep/prep_organoid_atlases.py all    # or: brain | gut | disease
```

- **Inputs:** `$DEVO_PAPER_DATA/organoid_disease/hnoca/{hnoca_cleanedmeta.h5ad, disease_atlas.h5ad}`,
  `$DEVO_PAPER_DATA/organoid_disease/heoca/gut_scpoli_integration.h5ad`; the gene panel
  `$DEVO_PAPER_WORK/embryo/datasets/filtered_genes.npy` (variable `DEVO_GENE_LIST`)
- **Outputs:** in `$DEVO_PAPER_WORK/organoid_disease/atlases/`: `hnoca_cleanedmeta_processed.h5ad`,
  `splits_hnoca_cleanedmeta.npz`, `gut_scpoli_integration_<tissue>_processed.h5ad`,
  `splits_gut_scpoli_integration_<tissue>.npz`, `disease_atlas_processed.h5ad`
- **Scripts:** [`pipeline/organoid_disease/data_prep/prep_organoid_atlases.py`](../pipeline/organoid_disease/data_prep/prep_organoid_atlases.py),
  [`pipeline/organoid_disease/modules/organoid_common.py`](../pipeline/organoid_disease/modules/organoid_common.py)
- **Resources:** the brain atlas (1,770,578 cells) needs about 100 GB of memory.

## Step 2. Integrate consecutive culture days of each study by CCA

For each study and each pair of consecutive days, the script takes at most 20,000 cells per day (deterministic subsample of
`organoid_common`) and the 2,000 highly variable genes of the study, which are computed from the full transcriptome
(`DEVO_ORG_COUPLING_SPACE=hvg`, the default). It computes a joint PCA and integrates the two days with ALLCools
`SeuratIntegration` (`pca-cca`, 30 components, anchors with `k_anchor=5`, `k_score=30`, `k_filter=200`;
`integrate(..., row_normalize=False, k_weight=100, sd=1)`). The call needs the ALLCools installation with the local change
that [data and software](3_00_data_and_software.md) describes. A pair whose file exists is skipped. The anchor search of
ALLCools uses an approximate neighbor index, so a new run can return slightly different anchors.

```bash
# the 24 studies: 20 fold studies and 4 train-only studies
for S in $(PYTHONPATH=pipeline/organoid_disease/modules python -c "import organoid_common as OC; print(' '.join([s for f in OC.ORGANOID_FOLDS.values() for s in f] + OC.ORGANOID_FOLD_TRAIN_ONLY))" | tail -1); do
  ORGAN=$S bash pipeline/organoid_disease/data_prep/run_ksweep_cca.sh
done
```

- **Inputs:** atlas files of step 1; for the brain studies also the full atlas `hnoca_cleanedmeta.h5ad` (36,842 genes)
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/organoid_cca/<study>_hvg/integration_day<d1>_day<d2>.npz` (arrays `X_corr_1`,
  `X_corr_2`, `n_anchors`)
- **Scripts:** [`pipeline/organoid_disease/data_prep/run_ksweep_cca.sh`](../pipeline/organoid_disease/data_prep/run_ksweep_cca.sh),
  [`pipeline/organoid_disease/data_prep/organoid_cca.py`](../pipeline/organoid_disease/data_prep/organoid_cca.py)
- **Resources:** CPU, 8 CPUs; brain studies 10 to 16 min and 103 GB; HEOCA studies 1 to 2 min and 4 to 19 GB.

## Step 3. Solve the optimal-transport couplings and sample the trajectories of each study

For each study, moscot `TemporalProblem` couples consecutive days in the CCA space (epsilon 0.005, tau_a 0.95, tau_b 0.99995,
uniform marginals; low-rank Sinkhorn with rank 2,000 and batch size 3,000 when both days have more than 2,500 cells). The
coupling is normalized per row. The script then samples 20,000 trajectories over all days of the study: each trajectory moves
to the next day by one draw from the coupling row of its current cell (seed 42). The stored expression is on the model
scale (1,925 genes). The cell-type label of the sampled cell is given as the condition `growth_factor` for the first half of
the trajectories; the second half carries `unknown`.

```bash
ORGAN=<study> bash pipeline/organoid_disease/data_prep/run_ksweep_ot.sh      # for the same 24 studies
```

- **Inputs:** CCA files of step 2; atlas files of step 1; the gene panel
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg/devo_organoid_<study>_ot_alltime_data.zarr`
  (arrays `video` [20000, days, 1925], `real_cell_type`, `stage`, `split`, `src_row`, condition labels) and
  `devo_organoid_<study>_ot_alltime_data_cttrans.npz` (transition mass between cell types for every pair of days)
- **Scripts:** [`pipeline/organoid_disease/data_prep/run_ksweep_ot.sh`](../pipeline/organoid_disease/data_prep/run_ksweep_ot.sh),
  [`pipeline/organoid_disease/data_prep/precompute_ot_organoid.py`](../pipeline/organoid_disease/data_prep/precompute_ot_organoid.py)
- **Resources:** 1 GPU, 8 CPUs; 1 to 14 min per study; peak memory 16 GB (3 days, small study) to 97 GB (13 days, brain).

## Notes

- The download of the atlases is not scripted. Step 1 starts from the downloaded files.
- Step 1 comes from notebooks, so its resources were not measured apart from the memory of the brain atlas.
<!-- nav -->
[Contents](README.md) | Previous: [Organoids and disease: data and software](3_00_data_and_software.md) | Next: [Organoid benchmark: Devo models and their predictions](3_02_organoid_benchmark_devo.md)
