<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: held-out knockouts, held-out stages and the pretrained model](4b_06_zebrafish_heldout_knockouts_and_stages.md) | Next: [Mouse brain aging: atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md)
# Mouse brain aging: data and software

**Results section:** Devo predicts region-dependent aging of the mouse brain  
**Figures:** 5, S13, S14, S15

This page lists what the pages of this section need: the downloaded data, the software, the locations, and the names that later
pages use. The analysis itself starts in [Mouse brain aging: atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md).
The scripts of this section are in `pipeline/aging/` (data preparation, training, inference, scoring) and in `code/aging/`
(drawing). The lung section ([Lung adenocarcinoma progression: data and software](6_00_data_and_software.md)) uses the same
branch of the Devo package and several modules of `pipeline/aging/`.

## Downloaded data

| Data set | What it is | Source | Path that the scripts expect |
|---|---|---|---|
| MERFISH aging atlas of the mouse brain, cohort `aging_coronal` (Sun et al., Nature 2025) | 1,453,144 cells of 20 mice aged 3.4 to 34.5 months, one coronal section per mouse, 300 genes, 18 cell types; with cell type, subregion, batch and cell coordinates | Zenodo record 13883177, file `aging_coronal.h5ad` | `$DEVO_PAPER_DATA/aging/aging_coronal.h5ad` |
| Label-embedding tables `Bio-Medical-Llama-3-8B_embeddings_{stage,growth_factor,species,disease,drug}.tsv` | text embeddings (4,096 dimensions) of the age labels and cell-type labels that the model reads as conditions; no expression data | folder `datasets/` of the branch `spatial_release` of the Devo package | `$DEVO_PKG/datasets/` |

The mice form two batches (A and B). Each batch is a series of sections in the order of age. The held-out mice are 7, 57, 46, 80
and 86. The models, the age genes and the comparison methods are fitted on the other 15 mice.

The label-embedding tables were made with the language model Bio-Medical-Llama-3-8B (mean of the last hidden state of the label
text). The script that made them is not part of the Devo package; the tables are.

## Software

**Devo package.** The scripts of this section and of the lung section import the python package `devo` of the repository [siyuh/Devo](https://github.com/siyuh/Devo), commit `441fb846e7adb30680f0d86cdc70fdcfe96bf50d`. The models of this section were trained with an earlier state of the same code (branch `spatial_release` of the development repository, commit `60d29d0b31a7975a7ddef314ea029c88daf80edc`); the public commit gave bit-identical weights and generated cells in every case of its test `tests/equivalence`. The other sections of this
repository use the same public commit, so one checkout serves the whole repository. The scripts add `$DEVO_PKG` to the python path and read the label
tables from `$DEVO_PKG/datasets`. The package has no command-line entry point for these models. The entry points are scripts of
this repository:

| Script | Used in | Functions of the package that it calls |
|---|---|---|
| [`pipeline/aging/training/38_train_lung_npy.py`](../pipeline/aging/training/38_train_lung_npy.py) | training (aging and lung) | `devo.script_util.get_default_args`, `devo.model.get_models`, `devo.diffusion.create_diffusion(timestep_respacing="", flow_matching=True)`, `devo.train_utils.TrainLoop`, `devo.dataset.custom_collate` |
| [`pipeline/aging/inference/134_aging_rollout_eval.py`](../pipeline/aging/inference/134_aging_rollout_eval.py) | rollouts | `get_models`, `create_diffusion`, `devo.sample_utils` (sampler), `devo.helper.dist_util` |
| [`pipeline/aging/inference/150_niche_ig.py`](../pipeline/aging/inference/150_niche_ig.py) | attribution | `get_models`, `create_diffusion`, `devo.latent.get_codec` |

The settings of a model are environment variables that the package and the data loader
[`pipeline/aging/training/lung_npy_dataset.py`](../pipeline/aging/training/lung_npy_dataset.py) read. The launcher
[`pipeline/aging/training/run_aging_ctonly.sh`](../pipeline/aging/training/run_aging_ctonly.sh) sets them for the aging models:

| Variable | Value | Meaning |
|---|---|---|
| `DEVO_LATENT`, `DEVO_LATENT_K`, `DEVO_LATENT_REC` | `ae`, `100`, `1.0` | latent Devo: an autoencoder with 100 dimensions is learned jointly with the flow; reconstruction weight 1.0 |
| `DEVO_LATENT_BASIS` | `<store>/latent_basis_train.npz` | mean and SD of every gene over the training mice |
| `DEVO_FM_HIDDEN`, `DEVO_FM_WD`, `DEVO_FM_DROPOUT` | `1024`, `0.05`, `0.3` | hidden size, weight decay, dropout |
| `DEVO_FM_ANNEAL_STEPS` | `40000` | number of training steps |
| `DEVO_FM_NBR_MEAN`, `DEVO_LU_NBR_FILE` | `1`, `nbr_idx48.npy` | microenvironment = mean expression of the 48 nearest cells of the source cell |
| `DEVO_FM_NON_SPATIAL` | `True` for the `nosp` models only | the embedding of the microenvironment is set to zero |
| `DEVO_LU_LABEL`, `DEVO_LU_TGT_CT` | `celltype`, `src` | the label is the cell type only, never the region; the target label equals the source label |
| `DEVO_LU_AUG_NOISE` | `0.3` | noise augmentation of the expression |
| `DEVO_KEEP_CKPT`, `DEVO_FM_SAVE_INTERVAL` | `2500`, `2500` | checkpoint interval |
| `DEVO_NUM_WORKERS` | `10` | loader workers |
| `DEVO_FM_BS`, `DEVO_FM_LR` | not set | batch size 256 (default of the training script) and the default learning rate of the package |

Every Devo prediction of the aging and lung sections uses the same sampler: Heun, 10 steps, bf16 autocast, batches of 4,096
(file [`pipeline/aging/configs/eval_sampler.env`](../pipeline/aging/configs/eval_sampler.env); `134_aging_rollout_eval.py` sets
the same values as its defaults).

**Third-party packages.** PyTorch and `accelerate` (training and inference), scanpy and anndata (data preparation), moscot
with JAX 0.6.2 on a GPU (list of transitions), matplotlib 3.10.7 (drawing). The versions of PyTorch, `accelerate`, scanpy,
anndata and moscot are not recorded. The scoring scripts run with python 3.12.2, numpy 2.3.4, pandas 2.3.3, scipy 1.16.2,
scikit-learn 1.7.2, statsmodels 0.14.5 and pyarrow 24.0.0. No package is patched. No token or key is needed.

**Shared drawing modules.** [`code/aging/paperstyle.py`](../code/aging/paperstyle.py) (fonts, colours, violin plots, saving) and
[`code/aging/page_style.py`](../code/aging/page_style.py) (significance stars and panel titles) are imported by every drawing
script of Figures 5, 6 and S13 to S17.

## Locations and environment variables

[`pipeline/env.sh`](../pipeline/env.sh) defines `DEVO_PAPER_REPO`, `DEVO_PAPER_DATA` (downloaded data, default `data/`) and
`DEVO_PAPER_WORK` (intermediate files, checkpoints and predictions, default `work/`). `DEVO_PKG` has no default.
[`code/common/paths.py`](../code/common/paths.py) gives the same locations to the python scripts, and `DEVO_PAPER_OUT` (default
`panels/`) for the drawing scripts. In the wrappers, `PY` names the python of the Devo environment and `PYM` the python of the
moscot environment; both default to `python`.

## Conventions

All intermediate files of this section are in the run directory `$DEVO_PAPER_WORK/aging/`:

| Folder of the run directory | Contents |
|---|---|
| `datasets/aging_moscot_npy`, `datasets/aging_rawxy_ctreg`, `datasets/aging_h5_fwd` | intermediate stores |
| `datasets/aging_h5ct_{fwd,rand,ot50}` | the stores that training, inference and scoring read; one store per pairing rule |
| `aging_h5ct_latent_<arm>/` | checkpoints of one model |
| `results/aging_rollout_h5ct/` | age genes, rollouts and their scores |
| `results/niche_ig/aging/` | predictions with substituted microenvironments, attributions and their reports |
| `tables/aging`, `tables/supp_niche`, `tables/regional` | the tables of the panels; copies are in `source_data/aging/` |

- **Store.** A store is a folder with the expression matrix (`X.npy`), cell coordinates (`xy.npy`), neighbour indices
  (`nbr_idx48.npy`), cell annotations (`meta.parquet`, `meta.json`) and index tables of source and target cells.
- **Run names.** A model is named `aging_h5ct_latent_<arm>` with `<arm>` = `{sp,nosp}_{ot50,fwd,rand}`. `sp` is Devo spatial and
  `nosp` is Devo no spatial. `ot50`, `fwd` and `rand` are the three pairing rules. Figure 5 and Figures S14 and S15 use the two
  `ot50` models. Figure S13C uses all six models.
- **Model names in the tables.** `DEVO spatial`, `DEVO no-spatial`, `Linear sc` and `LR` (a ridge regression that the tables
  keep and the panels of Figure 5 do not show).
- **Mouse numbers.** A section is named by the number of its mouse. A rollout is named by its start mouse; the two long
  rollouts start at mouse 7 (batch A) and mouse 57 (batch B).
- **Group.** A group is one cell type in one subregion, for example `Astrocyte in CC/ACO`.
- **Drawing scripts** read `source_data/aging/` and write to `panels/<Figure>/`. To draw from recomputed tables, copy the tables
  of the run directory into `source_data/aging/` first.

Four wrappers run the chain. Each page gives the single commands as well.

```bash
source pipeline/env.sh; export DEVO_PKG=/path/to/Devo
bash pipeline/aging/data_prep/aging_1_data.sh 0
bash pipeline/aging/training/aging_2_train.sh "sp_ot50 nosp_ot50 sp_fwd nosp_fwd sp_rand nosp_rand" "0 1 2 3 4 5"
bash pipeline/aging/inference/aging_3_infer.sh "sp_ot50 nosp_ot50 sp_fwd nosp_fwd sp_rand nosp_rand" 0
NIG_GPU=0 python pipeline/aging/inference/150_niche_ig.py aging
NIG_GPU=0 NIG_PERM=1 python pipeline/aging/inference/150_niche_ig.py aging
bash pipeline/aging/scoring/aging_4_tables.sh
```

**Resources.** Data preparation needs one GPU for the list of transitions and for the pairing. Training needs one GPU per
model. The rollouts and the attribution need one GPU. All scoring steps of this section run on a CPU: as one job on 8 CPU cores
they take about 3 minutes with a peak memory of 6.1 GB.

**Comparing recomputed tables.** [`pipeline/aging/scoring/compare_tables.py`](../pipeline/aging/scoring/compare_tables.py)
compares every file of `source_data/aging/` (or, with the argument `lung`, of `source_data/lung/`) with the file of the same name
in the run directory. It reports the largest absolute difference of the numeric values and writes
`$DEVO_PAPER_WORK/<group>/tables/compare_with_source_data.tsv`. Small differences in the last digits come from the numpy and
BLAS builds and, for mixed models, from the optimiser.

```bash
python pipeline/aging/scoring/compare_tables.py aging
```
<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: held-out knockouts, held-out stages and the pretrained model](4b_06_zebrafish_heldout_knockouts_and_stages.md) | Next: [Mouse brain aging: atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md)
