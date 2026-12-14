<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: a dose level that is absent from training](4a_06_morphogen_heldout_dose.md) | Next: [Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md)
# Zebrafish knockout atlas: data and software

**Results section:** Devo predicts how genetic knockouts alter zebrafish development  
**Figures:** 4D to 4I, S11, S12

This page lists what the zebrafish knockout benchmark needs before its first step: the downloaded data, the files that come
from the embryo part of the pipeline, the software, the locations, and the names that the later pages use. The pipeline
scripts are in `pipeline/zebrafish/` and the plotting scripts are in `code/zebrafish/`. The pages that follow are:

1. [Atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md) (Figure 4D, S11A)
2. [Training and predictions of Devo, STATE, CellFlow and the reference predictions](4b_02_zebrafish_training_and_predictions.md)
3. [Scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md) (Figure 4E, S11B to S11D)
4. [Later stages predicted from early stages](4b_04_zebrafish_later_stages.md) (Figure 4F, S11E, S11F)
5. [Tissue defects of the knockouts](4b_05_zebrafish_tissue_defects.md) (Figure 4G to 4I, S12)
6. [Held-out knockouts, held-out stages and the pretrained model](4b_06_zebrafish_heldout_knockouts_and_stages.md) (Figure S11G to S11I)

## Downloaded data

| Data set | What it is | Source | Path that the scripts expect |
|---|---|---|---|
| ZSCAPE genetic perturbation atlas, raw counts (Saunders et al., Nature 2023, DOI 10.1038/s41586-023-06720-2) | `zscape_perturb_full_raw_counts.mtx.gz` (3.0 GB), `zscape_perturb_full_cell_metadata.csv.gz` (316 MB), `zscape_perturb_full_gene_metadata.csv.gz` (0.6 MB) | Downloads page of the atlas, https://cole-trapnell-lab.github.io/zscape/downloads/ , section "Genetic Perturbation Atlas". The publication names the GEO accession GSE202639; the files of the GEO record are not used. | `$DEVO_PAPER_DATA/zscape/trapnell_s3/` |
| `zesta.h5ad` (6.2 GB) | The processed version of the same atlas that the CellFlow authors distribute: 2,686,684 cells x 2,000 genes, with the condition columns, the cell-type labels, the embedding `X_aligned` and the gene vectors `uns['gene_embeddings']` (ESM-2, 2,560 values per target gene) | https://huggingface.co/datasets/theislab/cellflow-datasets/resolve/main/zesta.h5ad (the file that `cellflow.datasets.zesta()` downloads) | `$DEVO_PAPER_DATA/zscape/zesta.h5ad` |

The benchmark uses the cells and the condition columns of `zesta.h5ad` and the raw counts of the atlas files. The file
`zesta.h5ad` does not record which ESM-2 model produced its gene vectors.

## Files from the embryo part of the pipeline

These files are produced by the pages of the embryo section of this book (pages with the prefix `2_`). The zebrafish scripts
read them from `$DEVO_PAPER_WORK/embryo/`.

| File | Used for | Path that the scripts expect (override) |
|---|---|---|
| `filtered_genes.npy` (the 1,925-gene panel), `HOM_AllOrganism.rpt` (ortholog table), `zebrafish_genes.csv` | gene mapping of the atlas | `$DEVO_PAPER_WORK/embryo/datasets/` (`ZSCAPE_DEVO_DATASETS`) |
| `GPT_embeddings_drug.tsv`, `GPT_embeddings_{disease,growth_factor,species}.tsv` | knockout tokens; conditioning tables of Devo in training and inference | the same folder |
| `stage_U_label_v2_alltime.tsv`, `GPT_embeddings_stage_alltime.tsv` | stage tables | the same folder (`ZSCAPE_EMBRYO_STAGE_TABLES`) |
| `basis_embryo_train.npz` (basis of the latent model) | Devo latent arms, training and inference | `$DEVO_PAPER_WORK/embryo/latent/` (`ZSCAPE_LATENT_BASIS`) |
| checkpoints `v2u_hoct_symdrop_s42` and `v2u_hoct_symdrop_latae200r5_s42`, file `model_step030000.pt`; the three training stores `devo_{human,mouse,zebrafish}_ot_alltime_data.zarr` | only the arms that start from the embryo model (`lat_ft`, `gene_ft`) | `$DEVO_PAPER_WORK/embryo/checkpoints/<run>/` (`FT_BASE`) and `$DEVO_PAPER_WORK/embryo/zarr/` (`ZSCAPE_ANCHOR_DIR`) |

Two small files are stored in the repository:

- [`pipeline/zebrafish/configs/ensembl_to_symbol_zebrafish.json`](../pipeline/zebrafish/configs/ensembl_to_symbol_zebrafish.json):
  Ensembl gene id to zebrafish symbol (662 KB). It is the table that the embryo part uses for the zebrafish embryo atlas. It
  was obtained from the mygene service; no script of this repository queries the service.
- [`pipeline/zebrafish/configs/ct_lr_cache_conditions.txt`](../pipeline/zebrafish/configs/ct_lr_cache_conditions.txt): the
  86 conditions for which a cell-type classifier is fitted (every target of the test table and its embryo half `#B`). No
  script writes this list.

## Software

**Devo package.** The repository [siyuh/Devo](https://github.com/siyuh/Devo), commit `441fb846e7adb30680f0d86cdc70fdcfe96bf50d`. The models of this section were trained with an earlier state of the same code (branch `latent-model` of the development repository, commit `1a448a8a5b4595504419777dfa22046257ba68eb`); the public commit gave bit-identical weights and generated cells in every case of its test `tests/equivalence`. The working copy that trained the models
differed from the earlier commit in one tracked file, `devo/train_utils.py`; the public commit contains that change. Training imports `devo.train_utils.TrainLoop`, the data
set class and the model builders from `$DEVO_PKG`. Inference imports `devo.script_util`, `devo.model`, `devo.diffusion`,
`devo.helper.dist_util` and `devo.sample_utils`. The training entry point is not the one of the package but
[`pipeline/zebrafish/training/train_otv4_ar_zscape.py`](../pipeline/zebrafish/training/train_otv4_ar_zscape.py).

| Environment | Used by | Packages |
|---|---|---|
| Devo environment | all steps except those of STATE and CellFlow | Python 3.12.7, torch 2.5.1, numpy 2.2.6, pandas 2.3.2, scipy 1.16.1, scikit-learn 1.7.1, anndata 0.12.2, scanpy 1.11.4, zarr 3.1.2, pynndescent 0.5.13, ALLCools 1.0.23, openTSNE 1.0.2, joblib 1.5.2, h5py 3.14.0, numba 0.61.2 |
| STATE environment | training and inference of STATE (the STATE data builder needs torch and anndata only) | arc-state 0.11.2 (commit `da4178c930dc917dac6b56faf10a33e21bd8e905`) with the local patch [`state_local_patch.diff`](../pipeline/baselines/configs/state_local_patch.diff) (switch `STATE_KEEP_ALL_CKPTS`); cell-load 0.10.4 with the local patch [`cell_load_local_patch.diff`](../pipeline/baselines/configs/cell_load_local_patch.diff) (switches `STATE_MMAP`, `STATE_BATCHED_FETCH`); torch 2.8.0, lightning 2.6.5, anndata 0.13.0 |
| CellFlow environment | training and inference of CellFlow | cellflow-tools 0.0.10.dev2 (commit `76796ef5fdafc14b610f3d8516540ac2663cbfeb`) with the local patch [`cellflow_local_patch.diff`](../pipeline/baselines/configs/cellflow_local_patch.diff) (files `src/cellflow/data/_dataloader.py` and `src/cellflow/training/_trainer.py`); jax 0.10.2, flax 0.12.7, optax 0.2.8, ott-jax 0.6.0 |

No step needs an access token.

## Locations and environment variables

Shell launchers source [`pipeline/env.sh`](../pipeline/env.sh), which defines `DEVO_PAPER_REPO`, `DEVO_PAPER_DATA`
(downloaded data, default `data/`) and `DEVO_PAPER_WORK` (intermediate files, default `work/`). Python scripts take the same
locations from [`code/common/paths.py`](../code/common/paths.py). Two modules are imported by every script of this part:

- [`pipeline/zebrafish/zscape_common.py`](../pipeline/zebrafish/zscape_common.py): locations of this part, condition ids,
  embryo halves and loading of the measured cells of a condition. Every pipeline script imports it.
- [`code/zebrafish/zs_common.py`](../code/zebrafish/zs_common.py): palette, display names of the methods, the bar plot with
  its tests, and the saving function. Every plotting script imports it.

Variables that the launchers read:

| Variable | Meaning |
|---|---|
| `DEVO_PKG` | checkout of the Devo package (required by the Devo launchers) |
| `PY_DEVO`, `PY_CELLFLOW` | python executables of the Devo and the CellFlow environment (default `python`) |
| `STATE_BIN` | folder with the `state` and `python` executables of the STATE environment |
| `ZSCAPE_DEVO_DATASETS`, `ZSCAPE_EMBRYO_WORK`, `ZSCAPE_EMBRYO_STAGE_TABLES`, `ZSCAPE_LATENT_BASIS`, `ZSCAPE_ANCHOR_DIR`, `FT_BASE` | other locations of the files of the embryo part (see the table above) |

The Devo launchers clear every inherited `DEVO_*` model switch before they set the switches of this benchmark. This is why
the location variables of this part start with `ZSCAPE_`.

## Folder layout

All outputs are below `$DEVO_PAPER_WORK/zebrafish/`, called `W` in the pages of this part.

| Folder | Content |
|---|---|
| `W/data/` | the atlas (`zscape_raw_full.h5ad`, `zscape_1925_lognorm.h5ad`), `tables/` (stage tables, knockout tokens), `devo_zarr/` (training stores of Devo) |
| `W/embedding/` | control PCA, its projection of all cells, effect sizes (`qc/`), cell-type classifiers (`ct_lr_cache/`) |
| `W/splits/`, `W/splits/v2/`, `W/splits/v3/` | held-out designs; `v3/` holds the final sets and the test table `tests.csv` |
| `W/runs/output_zs_<ARM>_<H>_s<SEED>/` | Devo runs |
| `W/state/<training>/`, `W/cellflow/<training>[_s<seed>]/` | STATE and CellFlow data and runs |
| `W/predictions_v3/`, `W/predictions_tc/` | generated cells (one `.npy` file per prediction and target); time course |
| `W/baselines/manifests_v3/`, `W/models/manifests/` | one text file per test and method: `tag|target|source` for every prediction |
| `W/scores_v3/` | score tables |
| `W/figure_tables/` | tables of the design panel and of the tissue-defect panels |

The 13 tables that the plotting scripts read are stored in `source_data/zebrafish/`. Each step that writes one of them
names it. The plotting scripts write to `panels/<Figure>/`.

## Names used in the pages of this part

- **Condition.** A knockout at one stage, written `<knockout>@<hpf>`, for example `tbx16+msgn1@36`. `control@36~P12+P13`
  means the control cells of that stage on the hash plates P12 and P13 (the plate is the third field of the embryo hash
  `Oligo`). If a plate filter leaves fewer than 300 control cells, all control cells of the stage are used. The suffixes
  `#A` and `#B` are the two halves of the embryos of a condition (seed 20261119).
- **Held-out set** (H1, H2, H2strict, H3, H4). A list of conditions that are removed from training. One model is trained
  per held-out set and seed.
- **Source** (S1, S2, S3). The cells from which a held-out condition is predicted: S1 = control cells of the same stage,
  S2 = control cells of an earlier stage, S3 = cells of the same knockout at an earlier stage.
- **Test.** A held-out set with a source:

  | Test | Held out | Source | Targets | Figures |
  |---|---|---|---|---|
  | `1_H1xS1` | 15 knockout x stage combinations | control cells of the target stage | 15 | 4D, S11A, S11D |
  | `2_H1xS2` | the same, targets after 18 hpf | control cells at 18 hpf | 14 | 4E, S11B, S11C, S11I |
  | `3_H2xS1` | 5 knockouts at every stage | control cells of the target stage | 16 | S11A, S11G, S11I |
  | `3_H2strictxS1` | the same and every knockout that shares a target gene | control cells of the target stage | 19 | none |
  | `4_H3xS3` | every condition at 48 hpf | the same condition at 36 hpf | 15 | S11A, S11H |
  | `5_H3xS2` | every condition at 48 hpf | control cells at 18 hpf and at 24 hpf | 16 (32 rows) | none |
  | `6_H4xS3` | stages after 24 hpf of 5 knockouts | the same knockout at 24 hpf | 8 | S11F |
  | `7_H4xS2` | stages after 24 hpf of 5 knockouts | control cells at 18 hpf | 8 | 4D, 4F to 4I, S11A, S11E, S11F, S11I, S12 |

- **Training of STATE or CellFlow.** Named by held-out set and source: H1S1, H2S1, H2strictS1, H1S2, H3S3, H4S3, H4S2.
- **Method names in the tables.** `lat_sc` is Devo as the paper reports it for this benchmark: the latent model, random
  initialization, trained on the knockout atlas only. `lat_ft` is the latent model that is initialized from the embryo model.
  `gene_sc` and `gene_ft` are the same two arms of the gene-space model. The suffix `_roll` marks a rollout through the
  measured intermediate stages. `state` and `cellflow` are the comparison methods. Reference predictions: `identity` (the
  source cells unchanged; shown as Source Ctrl, or as Copy Stage when the source is the same knockout), `nearest_stage`
  (Copy Stage), `last_effect` (Copy Effect), `mean_other_ko` (Perturb Mean), `ctrl_tgtstage` (Target Ctrl) and `ceiling`
  (replicate embryos). The seed of a model is in the name of its prediction: no suffix for the first seed, `_s1` and `_s2`
  for the other two.

One point differs from the embryo part: the Devo training pairs of this benchmark are random cell pairs between a source
condition and a target condition. No optimal transport is computed in this part.
<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: a dose level that is absent from training](4a_06_morphogen_heldout_dose.md) | Next: [Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md)
