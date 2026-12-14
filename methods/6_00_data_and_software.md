<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: regional rate of aging](5_05_aging_regional_rate.md) | Next: [Lung adenocarcinoma progression: dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md)
# Lung adenocarcinoma progression: data and software

**Results section:** Devo predicts the progression of lung precursor lesions  
**Figures:** 6, S16, S17

This page lists what the pages of this section need: the input data, the software, the locations, and the names that later
pages use. The analysis starts in
[Lung adenocarcinoma progression: dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md). The
scripts of this section are in `pipeline/lung/` and `code/lung/`. The section uses the same branch of the Devo package as the
aging section and several modules of `pipeline/aging/` and `code/aging/`; they are described in
[Mouse brain aging: data and software](5_00_data_and_software.md) and listed below.

## Input data

| Data set | What it is | Source | Path that the scripts expect |
|---|---|---|---|
| Visium CytAssist sections of lung adenocarcinoma progression (Peng et al., Cancer Cell 2026) | precursor lesions (AAH, AIS, MIA) and LUADs of 25 patients, 55 sections | GEO GSE307534, file `GSE307534_RAW.tar` | not read directly; see the next two rows |
| `lung_progress.h5ad` | raw counts of all sections in one AnnData (`obs` columns `patient`, `sample_id`, `stage`; spot coordinates in `obsm['spatial']`) | made from the GEO archive; no script of this repository produces it | `$DEVO_PAPER_DATA/lung/lung_progress.h5ad` |
| `lung_visium_tacco.h5ad` | TACCO deconvolution of every spot (cell-type proportions) | made by a TACCO run; no script of this repository produces it, and the single-cell reference is not recorded | `$DEVO_PAPER_DATA/lung/lung_visium_tacco.h5ad` |
| Label-embedding tables `GPT_LUNG_embeddings_{stage,growth_factor,species,disease,drug}.tsv` | text embeddings (3,072 dimensions, OpenAI model `text-embedding-3-large`) of the stage labels and cell-type labels; no expression data | folder `datasets/` of the branch `spatial_release` of the Devo package | `$DEVO_PKG/datasets/` |

The chain of this section starts at the two AnnData files. The store has 627,092 spots and 1,500 highly variable genes. Spots
of the stage `Normal` are dropped (one patient), which leaves 24 patients. The held-out patients are P1 (AAH), P3 (AIS) and P10
(MIA); the figures show P1 and P3. The script that made the label-embedding tables is not part of the Devo package; the tables
are.

## Software

**Devo package.** As in the aging section: the repository [siyuh/Devo](https://github.com/siyuh/Devo), commit `441fb846e7adb30680f0d86cdc70fdcfe96bf50d`. The models of this section were trained with an earlier state of the same code (branch `spatial_release` of the development repository, commit `60d29d0b31a7975a7ddef314ea029c88daf80edc`); the public commit gave bit-identical weights and generated cells in every case of its test `tests/equivalence`. Entry points:

| Script | Used in | Functions of the package that it calls |
|---|---|---|
| [`pipeline/aging/training/38_train_lung_npy.py`](../pipeline/aging/training/38_train_lung_npy.py), called by [`pipeline/lung/training/run_latent_fix.sh`](../pipeline/lung/training/run_latent_fix.sh) | training | `get_default_args`, `get_models`, `create_diffusion(timestep_respacing="", flow_matching=True)`, `TrainLoop` |
| [`pipeline/lung/inference/39_deg_eval_lung15.py`](../pipeline/lung/inference/39_deg_eval_lung15.py) | prediction | `get_models`, `create_diffusion`, `devo.sample_utils` |
| [`pipeline/lung/inference/prep_niche_projection.py`](../pipeline/lung/inference/prep_niche_projection.py) | representations of the microenvironment | `get_models` (layers `spatial_embed`) |

**Modules of the aging section that this section uses.**

- [`pipeline/aging/training/38_train_lung_npy.py`](../pipeline/aging/training/38_train_lung_npy.py): training entry point.
- [`pipeline/aging/training/lung_npy_dataset.py`](../pipeline/aging/training/lung_npy_dataset.py): its data loader.
- [`pipeline/aging/configs/eval_sampler.env`](../pipeline/aging/configs/eval_sampler.env): sampler settings.
- [`pipeline/aging/scoring/compare_tables.py`](../pipeline/aging/scoring/compare_tables.py): comparison of recomputed tables with `source_data/lung/` (`python pipeline/aging/scoring/compare_tables.py lung`).
- [`code/aging/paperstyle.py`](../code/aging/paperstyle.py) and [`code/aging/page_style.py`](../code/aging/page_style.py): style modules of every drawing script.

Settings that the launchers pass as environment variables:

| Variable | Value | Meaning |
|---|---|---|
| `DEVO_LATENT`, `DEVO_LATENT_K`, `DEVO_LATENT_REC`, `DEVO_LATENT_BASIS` | `ae`, `100`, `1.0`, `<store>/latent_basis_train.npz` | latent Devo with 100 dimensions; mean and SD of every gene over the training patients |
| `DEVO_FM_HIDDEN`, `DEVO_FM_WD` | `1024`, `0.05` | hidden size, weight decay |
| `DEVO_LU_TGT_CT`, `DEVO_LU_TGT_CT_P_START`, `DEVO_LU_TGT_CT_P_END` | `mix`, `0`, `1` (training) | the cell-type label of the target is replaced by the null label with a probability that rises linearly from 0 to 1 over the schedule of 40,000 steps |
| `DEVO_LU_TGT_CT` | `unknown` (inference) | the cell-type label of the target is always withheld |
| `DEVO_FM_NBR_MEAN` | `1` (Devo spatial) | microenvironment = mean expression of the 6 nearest spots of the source spot |
| `DEVO_FM_NON_SPATIAL` (training), `DEVO_LU_FORCE_NONSPATIAL` (inference) | `True`, `1` (Devo no spatial) | the embedding of the microenvironment is set to zero |
| `DEVO_KEEP_CKPT`, `DEVO_FM_SAVE_INTERVAL` | `10000`, `5000` | checkpoints; the paper uses `ckpt_010000.pt` (the weights at 10,000 steps, not the EMA weights) |
| `DEVO_LU_TESTSPLIT` | `test` | the 24,000 optimal-transport test pairs of P1, P3 and P10 |
| sampler (`eval_sampler.env`) | `DEVO_FM_STEPS=10 DEVO_FM_SOLVER=heun DEVO_FM_AMP=bf16 DEVO_EVAL_BS=4096 DEVO_FM_CACHE=1` | Heun, 10 steps, bf16; torch seed 1003 |

**Third-party packages.** moscot (SpatioTemporalProblem and TemporalProblem, JAX 0.6.2, GPU) for the pairing; scanpy and
anndata for the data preparation; TACCO for the deconvolution, which is not part of this repository; PyTorch and `accelerate`
for training and inference; umap-learn for the UMAP of Figure S17A; matplotlib 3.10.7 for drawing. The versions of moscot,
scanpy, anndata, TACCO, PyTorch, `accelerate` and umap-learn are not recorded. The scoring scripts run with python 3.12.2,
numpy 2.3.4, pandas 2.3.3, scipy 1.16.2 and scikit-learn 1.7.2. No package is patched. No token or key is needed.

## Locations and environment variables

As in the aging section: [`pipeline/env.sh`](../pipeline/env.sh) and [`code/common/paths.py`](../code/common/paths.py) define
`DEVO_PAPER_DATA`, `DEVO_PAPER_WORK` and `DEVO_PAPER_OUT`; `DEVO_PKG` has no default. `PY` and `PYM` name the python of the Devo
environment and of the moscot environment in the wrappers.

## Conventions

All intermediate files of this section are in the run directory `$DEVO_PAPER_WORK/lung/`:

| Folder of the run directory | Contents |
|---|---|
| `datasets/lung_npy`, `datasets/lung_moscot` | base store; AnnData for moscot and the pairs |
| `datasets/lung_moscot_npy` | the paired store that training, inference and scoring read |
| `lung15_latent_dyn_{nbrmean,nosp}/`, `lung15_latent_dyn_{nbrmean,nosp}_c10k/` | checkpoints; link to the checkpoint at 10,000 steps |
| `results/lung_visium_s100_dyn10k_{nbrmean,nospat}/` | prediction dumps |
| `results/lung_protocol_benchmark/dyn10k/`, `results/lung_progression/` | score tables |
| `intermediate/` | representations of the microenvironment |
| `tables/lung`, `tables/supp_general`, `tables/alpha_sweep` | the tables of the panels; copies are in `source_data/lung/` |

- **Run names.** `nbrmean` is Devo spatial; `nosp` (training) and `nospat` (prediction) are Devo no spatial.
- **Stages and transitions.** The stage coordinate is 0, 1, 2, 3 for AAH, AIS, MIA, LUAD. A transition is written `AAH->LUAD`.
  The transitions of the figures are `AAH->LUAD` (P1) and `AIS->LUAD` (P3).
- **Cell type of a spot.** The cell type with the largest TACCO proportion.
- **Differentially expressed genes (DEGs) of a transition.** Genes with an absolute standardised mean difference of at least
  0.25 between the two stages on spots of the training patients.
- **Drawing scripts** read `source_data/lung/` and write to `panels/<Figure>/`. To draw from recomputed tables, copy the tables of
  the run directory into `source_data/lung/` first.

The wrappers run the chain. Each page gives the single commands as well.

```bash
source pipeline/env.sh; export DEVO_PKG=/path/to/Devo
bash pipeline/lung/data_prep/lung_1_data.sh
bash pipeline/lung/training/lung_2_train.sh 0 1
bash pipeline/lung/inference/lung_3_infer.sh 0 1
mkdir -p $DEVO_PAPER_WORK/lung/intermediate
NPROJ_DUMP=$DEVO_PAPER_WORK/lung/intermediate/lung_niche_projection_reps.npz NPROJ_DUMP_ONLY=1 DEVO_GPU=0 \
  python pipeline/lung/inference/prep_niche_projection.py
bash pipeline/lung/scoring/lung_4_tables.sh
```

**Resources.** The pairing needs one GPU and the moscot environment. Training and prediction need one GPU per model. The
representations of the microenvironment need one GPU. The other scoring steps run on a CPU (8 threads).
<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: regional rate of aging](5_05_aging_regional_rate.md) | Next: [Lung adenocarcinoma progression: dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md)
