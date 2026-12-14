<!-- nav -->
[Contents](README.md) | Previous: [Component ablation](2_19_ablation.md) | Next: [Organoid atlases: preprocessing and trajectories within a study](3_01_organoid_atlases_and_trajectories.md)
# Organoids and disease: data and software

**Results section:** Development and its diversion by disease in human organoids  
**Figures:** 3A to 3I, S9A to S9D

This page lists what the organoid and disease pages need before the first step: the downloaded data, the files that come
from other parts of the repository, the software, the locations and the conventions. The analysis pages are
[organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md),
[Devo models of the benchmark](3_02_organoid_benchmark_devo.md),
[comparison methods of the benchmark](3_03_organoid_benchmark_comparison_methods.md),
[scores and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md),
[glioblastoma organoids](3_05_glioblastoma_organoids.md),
[mouse cortex atlas of ASD mutants](3_06_asd_mouse_cortex_data.md),
[developmental delay of the mutants](3_07_asd_developmental_delay.md) and
[the ASD condition token](3_08_asd_token_effect.md).
All scripts are under `pipeline/organoid_disease/` (folders `data_prep/`, `training/`, `inference/`, `scoring/`, `modules/`,
`configs/`) and `code/organoid_disease/` (panels).

## Downloaded data

| data set | what it is | source | path that the scripts expect |
|---|---|---|---|
| HNOCA, human neural organoid cell atlas (He et al. 2024) | `hnoca_cleanedmeta.h5ad`: 1,770,578 cells, 36,842 genes, count layer `counts_lengthnorm` | Zenodo record 14161275 | `$DEVO_PAPER_DATA/organoid_disease/hnoca/hnoca_cleanedmeta.h5ad` |
| Disease organoid atlas (part of the HNOCA release) | `disease_atlas.h5ad`: 409,277 cells, 14,323 genes, log-normalized values, no count layer; 11 publications of diseased and control neural organoids | Zenodo record 14161275 | `$DEVO_PAPER_DATA/organoid_disease/hnoca/disease_atlas.h5ad` |
| HEOCA, human endoderm organoid cell atlas (Xu et al. 2025) | `gut_scpoli_integration.h5ad`: all tissues, count layer `counts`, full transcriptome in the `raw` slot | Zenodo record 15464619 | `$DEVO_PAPER_DATA/organoid_disease/heoca/gut_scpoli_integration.h5ad` |
| Mouse cortex atlas of 11 ASD-gene mutants and wild type | 4 Seurat files `GSE328363_{cx_e14,cx_p4,cx_p14,cb_p4}_diet_seurat_RNA_assay.rds` (raw counts); the three cortex files are used | GEO GSE328363 | `$DEVO_PAPER_DATA/organoid_disease/schwarz2026/` |
| ESM-2 protein language model | weights `facebook/esm2_t33_650M_UR50D` | Hugging Face model hub | downloaded by the `transformers` library at the first call (step 5 of [mouse cortex atlas](3_06_asd_mouse_cortex_data.md)) |
| Mouse protein sequences of the 11 genes | UniProt reviewed entries (organism 10090); accessions and sequences are stored, so no query is needed | UniProt | [`pipeline/organoid_disease/configs/esm_mouse.json`](../pipeline/organoid_disease/configs/esm_mouse.json) |
| Glioblastoma meta-modules (Neftel et al. 2019) | 8 gene lists (AC, OPC, NPC1, NPC2, MES1, MES2, G1/S, G2/M); only the column `SYMBOL` is read | accession: see the data availability statement of the paper | `pipeline/organoid_disease/configs/neftel2019/NEFTEL_*_2019.tsv` (in the repository) |
| GO Biological Process 2023 gene sets | Enrichr library, 5,406 gene sets, 1.4 MB | Enrichr; command and checksum in step 10 of [the ASD condition token](3_08_asd_token_effect.md) | `source_data/organoid_disease/asd/GO_Biological_Process_2023.gmt` |

No checksum of the atlas files is recorded. The chain starts from the downloaded files; the download itself is not scripted.

## Files from other parts of the repository

| file | used by | where it comes from |
|---|---|---|
| `filtered_genes.npy` (1,925-gene panel) | every loader (variable `DEVO_GENE_LIST`) | embryo section, `$DEVO_PAPER_WORK/embryo/datasets/` |
| `GPT_embeddings_stage_alltime.tsv`, `stage_U_label_v2_alltime.tsv`, `stage_U_label_v2.tsv` | training and inference of every Devo model | embryo section, `$DEVO_PAPER_WORK/embryo/datasets/` ([`make_alltime_stage_tables.py`](../pipeline/embryo/data_prep/make_alltime_stage_tables.py)) |
| `GPT_embeddings_{disease,drug,growth_factor,species}.tsv` | every Devo model | conditioning tables of the Devo package, in the folder `DEVO_DATASETS_DIR` |
| `v2u_hoct_symdrop_s<seed>/model_step030000.pt` (gene-space embryo model, seeds 42, 1, 2) | fine-tuning in the glioblastoma and mouse cortex pages | embryo section, `$DEVO_PAPER_WORK/embryo/checkpoints/` |
| `v2u_hoct_symdrop_latae200r5_s<seed>/model_step030000.pt` and `latent/basis_embryo_train.npz` (latent embryo model of Figure 2) | zero-shot use in the benchmark | embryo section, `$DEVO_PAPER_WORK/embryo/` |
| embryo training zarrs of human, mouse and zebrafish | organoid model of the glioblastoma page | embryo section, `$DEVO_PAPER_WORK/embryo/zarr/` |
| STATE runs `state_expr_nc_tgt_bal{,_s1,_s2}` and the data build `state_expr_nc_tgt`; CellFlow runs `cellflow_gene_abl_aln_u_s{0,1,2}` | zero-shot use in the benchmark; `pert_features.pt` and `dev.h5ad` of the build are also read when the STATE data of a fold are built | comparison-methods part of the embryo section, `$DEVO_PAPER_WORK/baselines/checkpoints/` and `$DEVO_PAPER_WORK/baselines/state_data/` |
| `splits_disease_atlas.npz` (cell names of the train, val and test split of the disease atlas) | pair builders of [the ASD condition token](3_08_asd_token_effect.md) | no script of this repository writes it; expected in `$DEVO_PAPER_WORK/organoid_disease/atlases/` |

## Software

**Devo package.** The repository [siyuh/Devo](https://github.com/siyuh/Devo), commit `73c55218d143b5a271d628fce44335ef36e7827f`. The models of this section were trained with an earlier state of the same code (branch `latent-model` of the development repository, commit `1a448a8a5b4595504419777dfa22046257ba68eb`); the public commit gave bit-identical weights and generated cells in every case of its test `tests/equivalence`. The variable `DEVO_PKG`
points to the checkout.

| environment | used by | packages |
|---|---|---|
| Devo | training, inference, scoring and every CPU step that is not listed below | Python 3.12.7, torch 2.5.1, numpy 2.2.6, pandas 2.3.2, scipy 1.16.1, scikit-learn 1.7.1, scanpy 1.11.4, anndata 0.12.2, zarr 3.1.2, h5py 3.14.0, statsmodels 0.14.5, transformers 4.56.1, pynndescent, joblib |
| CCA | step 2 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md) | Python 3.10.18, ALLCools 1.0.23 with one local change, scanpy 1.10.1, anndata 0.10.9, numpy 1.26.4 |
| optimal transport (GPU) | every step that solves a coupling (variable `DEVO_OT_PY`) | moscot 0.5.0, ott-jax 0.6.0, jax 0.9.0, scanpy 1.12, anndata 0.12.9, numpy 2.4.2, zarr 3.1.5 |
| DESeq2 | every DESeq2 step | pydeseq2 0.5.4, formulaic 1.2.2, formulaic_contrasts 1.0.0 |
| STATE | STATE steps of [comparison methods](3_03_organoid_benchmark_comparison_methods.md) (variable `STATE_BIN`) | arc-state 0.11.2 (commit `da4178c`), cell-load 0.10.4, torch 2.8.0, lightning 2.6.5; local patches [`state_local_patch.diff`](../pipeline/baselines/configs/state_local_patch.diff) and [`cell_load_local_patch.diff`](../pipeline/baselines/configs/cell_load_local_patch.diff) |
| CellFlow | CellFlow steps of the same page (variable `CELLFLOW_PY`) | cellflow-tools 0.0.10.dev2 (commit `76796ef`), jax 0.10.2, ott-jax 0.6.0, diffrax 0.7.2, flax 0.12.7, optax 0.2.8; local patch [`cellflow_local_patch.diff`](../pipeline/baselines/configs/cellflow_local_patch.diff) |
| R with Seurat | steps 1 and 2 of [mouse cortex atlas](3_06_asd_mouse_cortex_data.md) | versions not recorded |
| panels | scripts of `code/organoid_disease/` | matplotlib, pandas, scipy; gseapy 1.3.1 for Figure 3H |

**Local change to ALLCools.** In ALLCools 1.0.23 the method `SeuratIntegration.integrate` normalizes every row of the matrix
that it adjusts to unit length. The CCA step calls `integrate(..., row_normalize=False)` and needs an installation in which
this normalization is applied only when `row_normalize` is true. The embryo section uses the same change.

**Local patches of STATE and CellFlow.** The STATE launcher sets `STATE_MMAP=1` (reads the expression matrix from a
memory-mapped copy) and `STATE_KEEP_ALL_CKPTS=1` (keeps every periodic checkpoint). The CellFlow launcher sets
`CF_TRAIN_SEED` (seed of the batch order and of the step noise). These variables exist only in the patched packages. Without
the patches they are ignored without a message.

No step needs a key or a token.

## Locations and environment variables

- [`pipeline/env.sh`](../pipeline/env.sh) is sourced by every launcher. It defines `DEVO_PAPER_REPO`, `DEVO_PAPER_DATA`
  (downloaded data, default `data/`) and `DEVO_PAPER_WORK` (intermediate files, default `work/`). The launchers read
  `DEVO_PKG` (checkout of the Devo package).
  The STATE and CellFlow launchers source [`pipeline/baselines/lib/paths.sh`](../pipeline/baselines/lib/paths.sh), which adds
  `STATE_BIN` and `CELLFLOW_PY`.
- [`code/common/paths.py`](../code/common/paths.py) gives the same folders to the Python scripts (`DATA`, `WORK`, `SRC` =
  `source_data/`, `OUT` = `panels/`). [`code/common/style.py`](../code/common/style.py) sets the figure style.
- Other variables: `DEVO_PY` (python of the Devo environment, default `python`), `DEVO_OT_PY` (python of the
  optimal-transport environment), `DEVO_DATASETS_DIR` (folder of the conditioning tables, default
  `$DEVO_PAPER_WORK/embryo/datasets`), `DEVO_GENE_LIST` (gene panel file).
- A launcher with `#SBATCH` lines can be submitted to a scheduler or run with `bash`. All commands are run from the root of
  the repository after `source pipeline/env.sh`.

## Helper modules

- [`modules/organoid_common.py`](../pipeline/organoid_disease/modules/organoid_common.py): registry of the studies
  (`KSWEEP_STUDIES`: publication, cell-type column, culture days; `ORGANOID_FOLDS`: 5 folds with 20 held-out studies;
  `ORGANOID_FOLD_TRAIN_ONLY`: 4 studies that are in every training set; the glioblastoma patients `gbm_<patient>`), the cell
  loaders and the scale conversion.
- [`modules/organoid_make_testzarr.py`](../pipeline/organoid_disease/modules/organoid_make_testzarr.py): evaluation zarrs
  (one-step pairs and rollout chains), built on demand in `$DEVO_PAPER_WORK/organoid_disease/organoid_test_zarrs/`.
- [`modules/organoid_cache.py`](../pipeline/organoid_disease/modules/organoid_cache.py): cache of the real cells per study
  and day.
- [`modules/disease_common.py`](../pipeline/organoid_disease/modules/disease_common.py): loaders of the disease atlas and
  helpers that build a Devo model and its conditioning for the generators.
- [`modules/deseq_util.py`](../pipeline/organoid_disease/modules/deseq_util.py): pydeseq2 wrapper and gene filter.
- [`modules/schwarz_paths.py`](../pipeline/organoid_disease/modules/schwarz_paths.py): locations of the mouse cortex chain.
- [`modules/esm_embed.py`](../pipeline/organoid_disease/modules/esm_embed.py): ESM-2 embedding of protein sequences.
- [`code/organoid_disease/organoid_folds.py`](../code/organoid_disease/organoid_folds.py): the folds and the display names
  of the studies for the panel scripts.

## Conventions

- **Expression scale.** The model input is log1p(counts scaled to 10,000 per cell), where the total is taken over the
  1,925 panel genes after the subset. The loaders start from the count layer (`counts_lengthnorm` for HNOCA, `counts` for
  HEOCA). The disease atlas has no count layer: its values are converted with expm1 and normalized over the panel genes,
  which is exact because one constant per cell cancels.
- **Studies and folds.** A study key is `brain_<name>`, `int_<name>`, `lung_<name>` or `panc_<name>`. The benchmark uses 24
  studies: 20 studies in five folds (13 brain, 7 intestine, lung or pancreas) and 4 brain studies that are only trained on.
- **Stage label.** Every organoid cell carries the stage string `organoid culture day <D>`.
- **Run names.** Devo fold models: `v2u_hoct_symdrop_s<seed>_orgS_dA_f5la_loo_fold<k>`. Organoid model of the glioblastoma
  page: `v2u_hoct_symdrop_s<seed>_orgA_allstudy15`. Mouse cortex models: `v2u_schw2_<variant>_s<seed>`. Devo seeds are 42, 1
  and 2.
- **Prediction tags of the benchmark.** `dA_f5la_<study>_s<seed>[_s<step>]` (Devo fold model), `dA_f5zs_<study>_s<seed>` (Devo
  embryo model, zero-shot), `f5stscratch<step>_s<seed>` and `f5cfscratch<iteration>_s<seed>` (STATE and CellFlow fold models),
  `f5stzs_s<seed>` and `f5cfzs_s<seed>` (zero-shot), `f5_copy`, `f5_dtlin*` (Copy and Linear). A one-step file is
  `pred_<tag>_1s_<study>_d<a>_d<b>_unknown.npy`; a rollout file is `pred_<tag>_ro_<study>_d<t>_unknown.npy`.
- **Folders under `$DEVO_PAPER_WORK/organoid_disease/`.** `atlases/` (processed atlas files and cell splits),
  `organoid_cca/`, `ksweep/datasets_ksweep_hvg/` (trajectory zarrs of the studies), `checkpoints/` (all Devo models of this
  section), `fold/` (bases, predictions, STATE and CellFlow runs, score tables of the benchmark), `organoid_score_cache/`,
  `disease/` (pseudobulks, DESeq2 tables and pairs of the disease atlas), `gbm/` (predictions and tables of the
  glioblastoma page), `schwarz2026/` (mouse cortex chain).
- **Tables of the panels.** The panel scripts read `source_data/organoid_disease/` and write to `panels/Figure3/` and
  `panels/FigureS9/`.
<!-- nav -->
[Contents](README.md) | Previous: [Component ablation](2_19_ablation.md) | Next: [Organoid atlases: preprocessing and trajectories within a study](3_01_organoid_atlases_and_trajectories.md)
