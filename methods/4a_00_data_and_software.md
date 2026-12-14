<!-- nav -->
[Contents](README.md) | Previous: [The ASD condition token: predicted effect, controls and interpretation](3_08_asd_token_effect.md) | Next: [Morphogen screen: gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)
# Morphogen screen: data and software

**Results section:** Devo predicts the response to untested morphogen combinations  
**Figures:** 4A to 4C, S10

This page lists what the morphogen pages need before the first step: the downloaded data, the files that come from other
parts of the repository, the software, the locations and the conventions. The analysis pages are
[gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md),
[held-out combinations](4a_02_morphogen_heldout_combinations.md),
[induction backgrounds](4a_03_morphogen_background_transfer.md),
[cross-validation over factor sets](4a_04_morphogen_cross_validation.md),
[marker programs](4a_05_morphogen_marker_programs.md) and
[held-out dose level](4a_06_morphogen_heldout_dose.md).
All scripts are under `pipeline/morphogen/` (data preparation, training, inference, scoring) and `code/morphogen/` (panels).

## Downloaded data

| data set | what it is | source | path that the scripts expect |
|---|---|---|---|
| Morphogen screen, raw counts | 711,338 induced neurons x 62,710 genes, raw counts; 206 cocktails of BMP4, CHIR, FGF8, RA, SHH and XAV; two induction backgrounds (NGN2, ASCL1); five plates | Lin et al., Science 389, eadn6121 (2025); GEO GSE249572 | `$DEVO_PAPER_DATA/morphogen/induced_neurons_morph.h5ad` |
| Morphogen screen, cell metadata | one row per cell, in the row order of the raw counts file; the scripts read the columns `morphogen` (cocktail name) and `sample` (plate) | made from the raw counts file with the recipe below | `$DEVO_PAPER_DATA/morphogen/morphogen_adata_meta.csv` |

The conversion of the deposited files of the accession to `induced_neurons_morph.h5ad` is not part of this repository. The
chain of the morphogen pages starts at this file.

**Recipe of the metadata table.** No script of the repository writes `morphogen_adata_meta.csv`. The table is the `obs`
table of the raw counts file with one added column `morphogen`. This column is the cocktail name. It is built from the seven
dose columns of `obs`, each converted with `str`:

```python
import os
import anndata as ad

d = os.environ["DEVO_PAPER_DATA"] + "/morphogen/"
obs = ad.read_h5ad(d + "induced_neurons_morph.h5ad", backed="r").obs.copy()
s = lambda c: obs[c].map(str)
obs["morphogen"] = ("BMP4_" + s("M_BMP4") + "ng/ml+CHIR_" + s("M_CHIR") + "uM+FGF8_" + s("M_FGF8") + "uM+PM_" + s("M_PM")
                    + "uM+RA_" + s("M_RA") + "uM+SHH_" + s("M_SHH") + "uM+XAV_" + s("M_XAV") + "uM")
obs.to_csv(d + "morphogen_adata_meta.csv")
```

A cocktail name has the form `BMP4_<a>ng/ml+CHIR_<b>uM+FGF8_<c>uM+PM_<d>uM+RA_<e>uM+SHH_<f>uM+XAV_<g>uM`. The control is
the name with all doses 0. The factor PM is 0 in all 206 cocktails.

## Files from other parts of the repository

These files must be in (or linked into) `$DEVO_PAPER_WORK/morphogen/datasets/` or at the stated place before the step that
uses them.

| file | used by | where it comes from |
|---|---|---|
| `filtered_genes.npy` | step 4 of [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md) | the 1,925-gene panel of the embryo model (`$DEVO_PAPER_WORK/embryo/datasets/`, see [embryo data preprocessing](2_01_embryo_atlases_and_gene_panel.md)) |
| `GPT_embeddings_growth_factor.tsv` | step 5 of the same page | text-embedding table of the condition labels of the Devo project (802 rows x 3,072 columns) |
| `GPT_embeddings_species.tsv`, `GPT_embeddings_drug.tsv`, `GPT_embeddings_disease.tsv` | every Devo run | tables of the Devo project; the data loader of the Devo package reads them from `../datasets/` relative to the working directory |
| `stage_U_label_v2_alltime.tsv`, `GPT_embeddings_stage_alltime.tsv` | every Devo run (stage "organoid culture day 10") | written by `pipeline/embryo/data_prep/make_alltime_stage_tables.py` to `$DEVO_PAPER_WORK/embryo/datasets/`; `lib/paths.sh` reads them there (variables `MORPH_STAGE_U`, `MORPH_STAGE_EMBED`) |

## Software

**Devo package.** The repository [siyuh/Devo](https://github.com/siyuh/Devo), commit `73c55218d143b5a271d628fce44335ef36e7827f`. The models of this section were trained with an earlier state of the same code (branch `latent-model` of the development repository, commit `1a448a8a5b4595504419777dfa22046257ba68eb`); the public commit gave bit-identical weights and generated cells in every case of its test `tests/equivalence`. The variable `DEVO_PKG`
must point to the checkout. The model, the loss, the training loop, the sampler and the data loader are in the package. The
pipeline calls the package in three ways.

- Training: the launchers call [`training/train_otv4_ar_hoct.py`](../pipeline/morphogen/training/train_otv4_ar_hoct.py)
  (the held-out dose page: [`training/train_otv4_ar_hoct_atomic.py`](../pipeline/morphogen/training/train_otv4_ar_hoct_atomic.py),
  the same entry point with atomic checkpoint files). It builds the model with `devo.script_util`, `devo.model` and
  `devo.diffusion` and runs `devo.train_utils.TrainLoop`. The arguments are the same in every Devo run:
  `--data morphogen1980_v3 --gene_size 1980 --flow_matching true --source_cond_mode isolated --residual_target false
  --delta_u_cond true --lambda_contrastive 0.0 --random_frame_pairs true --llama false --lambda_moment 1.0 --lr 1e-4
  --batch_size 256 --steps 10000 --seed <seed>`. Every run starts from random initialization. The launchers set
  `DEVO_GF_EMBED_PATH` (condition table), `DEVO_STAGE_U_PATH`, `DEVO_STAGE_EMBED_PATH`,
  `DEVO_EXCLUDE_STAGES="embryonic day 8.55"`, `DEVO_TRAIN_SPLIT_ONLY=1`, `DEVO_P_STAGE_TEXT_DROP=0.3`,
  `DEVO_P_STAGE_U_DROP=0.3` and `MORPH_ZARR` (training zarr). A latent run also sets `DEVO_LATENT=ae`, `DEVO_LATENT_K=200`,
  `DEVO_LATENT_REC=5` and `DEVO_LATENT_BASIS`.
- Inference: [`inference/eval_fm_morphogen.py`](../pipeline/morphogen/inference/eval_fm_morphogen.py)
  `--model_path <model_step010000.pt> --panel 1980 --split v3` loads the test zarr and draws one flow-matching sample per
  test row from the control cell of the row and the cocktail. It imports the model construction and the sampling from
  [`inference/eval_fm_organoid.py`](../pipeline/morphogen/inference/eval_fm_organoid.py). The weights are those of
  `model_step010000.pt`, not the EMA weights. torch and numpy are seeded with `DEVO_EVAL_SEED` (default 0).
- [`lib/check_gf_table.py`](../pipeline/morphogen/lib/check_gf_table.py) is called by every Devo launcher before training. It
  stops the run when `DEVO_GF_EMBED_PATH` is not set, when a training cocktail has no row in the condition table, or when
  the table does not separate cocktails.

**Python environments.**

| environment | used by | versions |
|---|---|---|
| Devo | data preparation, Devo training and inference, all scorers | Python 3.12.7, numpy 2.2.6, pandas 2.3.2, scipy 1.16.1, scikit-learn 1.7.1, anndata 0.12.2, h5py 3.14.0, zarr 3.1.2, torch 2.5.1, accelerate 1.13.0 |
| STATE (`STATE_ENV_BIN`) | all STATE launchers | Python 3.12.13, arc-state 0.11.2, cell-load 0.10.4, torch 2.8.0 (CUDA 12.8), lightning 2.6.5, pykeops 2.3, geomloss 0.3.1, anndata 0.13.0, zarr 3.2.1 |
| CellFlow (`CELLFLOW_ENV`) | the CellFlow launcher | Python 3.12.13, cellflow-tools 0.0.10.dev2+g76796ef5f, jax 0.10.2, ott-jax 0.6.0, diffrax 0.7.2, optax 0.2.8, anndata 0.13.0 |
| OT | `data_prep/ot_couple.py`, `data_prep/ot_couple_case.py` | Python 3.12.12, ott-jax 0.6.0, jax 0.9.0, numpy 2.4.2, pandas 2.3.3 |

STATE is installed from a checkout of its public repository (branch `main`, commit
`da4178c930dc917dac6b56faf10a33e21bd8e905`) with one local change: `src/state/tx/utils/__init__.py` writes a checkpoint
`step<N>.ckpt` at every validation point when `STATE_KEEP_ALL_CKPTS=1`. Three STATE launchers set this variable in order to
resume after an interrupted job. The change affects only which checkpoint files are written. The patch file is
`pipeline/baselines/configs/state_local_patch.diff` (the block of `STATE_KEEP_ALL_CKPTS`).

`STATE_ENV_BIN` (folder `bin` of the STATE environment), `CELLFLOW_ENV` (root of the CellFlow environment) and, if needed,
`CUDA_PATH` must be set by the reader. No script of the morphogen pages needs a token or a key (`use_wandb=false` in the
STATE runs).

Two helper scripts serve all STATE launchers:
[`data_prep/make_state_morphogen1980_v3.py`](../pipeline/morphogen/data_prep/make_state_morphogen1980_v3.py) builds the STATE
training data of one split, and
[`inference/state_morphogen_infer.py`](../pipeline/morphogen/inference/state_morphogen_infer.py) predicts the test rows in
the row order of the Devo output. [`lib/keops_geomloss_preflight.py`](../pipeline/morphogen/lib/keops_geomloss_preflight.py)
checks pykeops and geomloss on the GPU before a STATE run.

## Locations and environment variables

All commands are run from the root of the repository, after `source pipeline/env.sh`.

| variable | meaning | default |
|---|---|---|
| `DEVO_PAPER_DATA` | downloaded data sets | `<repo>/data` |
| `DEVO_PAPER_WORK` | intermediate files, checkpoints and predictions | `<repo>/work` |
| `DEVO_PKG` | checkout of the Devo package | none, must be set |

Python scripts read their locations from [`lib/mpaths.py`](../pipeline/morphogen/lib/mpaths.py), which imports
`code/common/paths.py`. Shell launchers source [`lib/paths.sh`](../pipeline/morphogen/lib/paths.sh), which sources
`pipeline/env.sh`, sets `PYTHONPATH`, and defines the function `morph_cd`. This function links `<run folder>/../datasets` to
`$DEVO_PAPER_WORK/morphogen/datasets`, because the data loader of the Devo package reads `../datasets/`.

Two helper modules are imported by the zarr builders and the scorers:
[`lib/panel_a_design_matrix.py`](../pipeline/morphogen/lib/panel_a_design_matrix.py) (cocktail parser, constants and the split
rule `train_v3`) and [`lib/panel_b_unseen_combo_v3.py`](../pipeline/morphogen/lib/panel_b_unseen_combo_v3.py) (loader of the
cells of the kept plates on the 1,980-gene panel).

## Conventions

**Folder layout.** All intermediate files are under `$DEVO_PAPER_WORK/morphogen/`. This folder has the same sub-folders as
`source_data/morphogen/`: a scorer that writes `$DEVO_PAPER_WORK/morphogen/<x>/results/<table>.csv` produces the table that
the repository holds as `source_data/morphogen/<x>/results/<table>.csv`. The plotting scripts read `source_data/morphogen/`.

| folder under `$DEVO_PAPER_WORK/morphogen/` | content |
|---|---|
| `datasets/` | gene panels, processed matrices, condition tables, zarrs of the deployed split |
| `design/` | strength table of Figure S10A; `panelB_model_arms.csv` |
| `deployed/` | runs of the first launchers on the deployed split (Devo, STATE, CellFlow) |
| `ot_pairing/morph/` | deployed split with random and OT pairing; the Devo runs `random_s*`, `ot_s*`, `lat_random_s*`, `lat_ot_s*` |
| `morph_bg/` | transfer between induction backgrounds |
| `morph_cv/` | cross-validation over factor sets |
| `morph_dose/` | held-out dose level; `deployed_copy/` holds the nearest-dose copy on the deployed split |
| `morphogen/`, `m3_rescore/` | marker programs; list of the training cocktails |

**Plates and wells.** The plates are named p1 to p5 (`sample` values `iGlut_post_p1`, `iGlut_post_p2`, `iGlut_pre`,
`iGABA_post`, `iGABA_pre`). p1, p2 and p3 are NGN2 plates (iGlut neurons); p4 and p5 are ASCL1 plates (iGABA neurons). Plate
p2 has no control cells and is not used. A well is one (cocktail, plate) pair with at least 40 cells.

**Pairs.** A training or test row is a pair of a control cell and a treated cell of the same plate.

**Seeds and run names.** Training seeds are 42, 7 and 13. A run folder of seed 42 has no suffix in most folders; seeds 7
and 13 have the suffix `_s7` and `_s13`. The Devo of the figures is the gene-space model with random pairing (runs
`random_s42`, `random_s7`, `random_s13` on the deployed split). Devo and STATE values in the panels are means over the
seeds per well, unless a page states that STATE has one seed.

**Zarr layout.** The zarr builders write the rows in build order with one row per chunk. A zarr of this layout has one file
per row and array. Writing and deleting it is slow on a network file system.

**Response R2.** The score of all bar panels is defined in step 7 of
[held-out combinations](4a_02_morphogen_heldout_combinations.md).
<!-- nav -->
[Contents](README.md) | Previous: [The ASD condition token: predicted effect, controls and interpretation](3_08_asd_token_effect.md) | Next: [Morphogen screen: gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)
