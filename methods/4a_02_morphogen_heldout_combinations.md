<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md) | Next: [Morphogen screen: transfer between induction backgrounds](4a_03_morphogen_background_transfer.md)
# Morphogen screen: held-out cocktails of the deployed split

**Results section:** Devo predicts the response to untested morphogen combinations  
**Paragraph of the main text:** "We trained Devo on a combinatorial morphogen screen in iPSC-derived induced neurons ..."  
**Figures:** 4B

This page answers the first question of the section: does Devo predict the transcriptional response to a held-out cocktail
more accurately than STATE, than an additive model and than a copy of the nearest training dose? The inputs are the
expression matrix, the zarrs of the deployed split, the condition table and the list of the training cocktails (steps 4 to 6
of [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)). Steps 1 to 6 build the training
pairs, train Devo, STATE and CellFlow, and generate the cells of the 99 held-out cocktails. Steps 7 to 9 compute the response
R2 of every held-out well for the models and for the model-free arms. Step 10 draws Figure 4B. The tables of this page hold
more runs than the panel draws (OT pairing, latent space, CellFlow, a first set of Devo runs); their steps are described
because the scoring scripts read them.

## Step 1. Build the training zarrs with random pairing and with OT pairing

`build_morph_pairs.py` with `MODE=prep` replays the row stream of the deployed training zarr and saves the rows (group,
control cell, treated cell) and, per plate, the PCA(50) coordinates of a control subsample (at most 2,000 cells) and of the
treated cells. `ot_couple.py` computes entropic optimal transport (ott-jax, CPU) per (cocktail, plate) training group between
the control subsample and all treated cells of the group. The cost is the squared Euclidean distance in the PCA space divided
by its mean. `MODE=draw` draws one control cell per training row from the coupling, with epsilon 0.02. `MODE=write` writes
the zarr. With `PAIRING=random` the zarr equals the deployed training zarr. With `PAIRING=ot` every row keeps its treated
cell and takes the drawn control cell. `verify_zarrs.py` checks both zarrs and that the data loader of the Devo package
returns their rows. `MODE=scan` of `ot_couple.py` (optional) reports the entropy of the coupling for several values of
epsilon on 8 groups.

```bash
MODE=prep python pipeline/morphogen/data_prep/build_morph_pairs.py
PAIRING=random MODE=write python pipeline/morphogen/data_prep/build_morph_pairs.py
MODE=draw EPS=0.02 python pipeline/morphogen/data_prep/ot_couple.py        # OT environment
PAIRING=ot MODE=write python pipeline/morphogen/data_prep/build_morph_pairs.py
python pipeline/morphogen/data_prep/verify_zarrs.py                        # needs DEVO_PKG and the environment of run_devo.sh
```

- **Inputs:** `morphogen_adata_panel1980_processed.h5ad` and the deployed training zarr (step 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/ot_pairing/morph/data/prep.npz`, `ot_choice.npz`, `ot_group_stats.csv`,
  `rows_random.npz`, `rows_ot.npz`, `morph_train_random.zarr`, `morph_train_ot.zarr`
- **Scripts:** [`pipeline/morphogen/data_prep/build_morph_pairs.py`](../pipeline/morphogen/data_prep/build_morph_pairs.py),
  [`pipeline/morphogen/data_prep/ot_couple.py`](../pipeline/morphogen/data_prep/ot_couple.py),
  [`pipeline/morphogen/data_prep/verify_zarrs.py`](../pipeline/morphogen/data_prep/verify_zarrs.py),
  [`pipeline/morphogen/lib/build_morphogen_zarr_v3.py`](../pipeline/morphogen/lib/build_morphogen_zarr_v3.py) (imported)
- **Resources:** `prep`: 12 CPUs, 48 GB, 19 s; each `write`: 8 to 9 min; `draw`: 16 CPUs, 48 GB, 7 min; check: 13 min

## Step 2. Build the basis of the latent runs

The script computes the mean, the standard deviation and a 200-component PCA of the z-scored training cells of the two zarrs
of step 1 (each cell once). The latent Devo runs of step 3 (`LAT=1`) read this basis. The panels do not draw the latent runs.

```bash
python pipeline/morphogen/data_prep/build_latent_basis.py
```

- **Inputs:** `rows_random.npz`, `rows_ot.npz` and the two training zarrs (step 1)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/ot_pairing/morph/latent/basis_morph_deployed_train.npz`
- **Scripts:** [`pipeline/morphogen/data_prep/build_latent_basis.py`](../pipeline/morphogen/data_prep/build_latent_basis.py)
- **Resources:** 16 CPUs, 64 GB, 24 s

## Step 3. Train Devo and generate the cells of the held-out cocktails

The launcher trains Devo from random initialization on a training zarr of step 1 (10,000 steps, learning rate 1e-4, batch
256; all arguments are in [data and software](4a_00_data_and_software.md)) and then generates one cell per row of the
deployed test zarr with the checkpoint `model_step010000.pt` (sampler seed 0). `ARM` selects the pairing and `LAT=1` selects
the latent model. The runs `random_s42`, `random_s7` and `random_s13` (random pairing, gene space) are the Devo of Figure 4B,
4C and S10E. The runs `ot_s*`, `lat_random_s*` and `lat_ot_s*` are in `scores_deployed.csv` and are not drawn.

```bash
for s in 42 7 13; do
  ARM=random SEED=$s bash pipeline/morphogen/training/run_devo.sh
  ARM=ot SEED=$s bash pipeline/morphogen/training/run_devo.sh
  LAT=1 ARM=random SEED=$s bash pipeline/morphogen/training/run_devo.sh
  LAT=1 ARM=ot SEED=$s bash pipeline/morphogen/training/run_devo.sh
done
```

- **Inputs:** training zarrs (step 1), basis (step 2), deployed test zarr and condition table (steps 5 and 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), stage tables
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/ot_pairing/morph/devo/output_hoct_symdrop_otm_[lat_]<ARM>_s<SEED>/model_step010000.pt`,
  `devo/results_[lat_]<ARM>_s<SEED>/step010000/morphogen_test_{generated,true,ctrl}_adata.h5ad` (three files with aligned
  rows; `condition` is the cocktail and `real_cell_type` is the plate)
- **Scripts:** [`pipeline/morphogen/training/run_devo.sh`](../pipeline/morphogen/training/run_devo.sh),
  [`pipeline/morphogen/training/train_otv4_ar_hoct.py`](../pipeline/morphogen/training/train_otv4_ar_hoct.py),
  [`pipeline/morphogen/inference/eval_fm_morphogen.py`](../pipeline/morphogen/inference/eval_fm_morphogen.py),
  [`pipeline/morphogen/inference/eval_fm_organoid.py`](../pipeline/morphogen/inference/eval_fm_organoid.py),
  [`pipeline/morphogen/lib/check_gf_table.py`](../pipeline/morphogen/lib/check_gf_table.py),
  [`pipeline/morphogen/lib/paths.sh`](../pipeline/morphogen/lib/paths.sh)
- **Resources:** 1 GPU, 12 CPUs, 48 GB; 1 h to 1 h 10 min per run

## Step 4. Train the Devo runs of the first launcher and generate their cells

A first launcher trains the same model on the deployed training zarr of
[gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md). The tables name these runs
`earlier_run_s42`, `earlier_run_s7`, `earlier_run_s13` (in `scores_deployed.csv`) and `Devo s<seed>` (in
`scores_deployed_copy.csv` and in the marker-program tables). No panel draws them. The scorers of steps 7 to 9 and of the
other morphogen pages read them, because each scorer first compares its own result for these runs with the table of step 7.
The run of seed 42 has a schedule of 50,000 steps (the default of `STEPS`) and its checkpoint of step 10,000 is used; seeds 7
and 13 have a schedule of 10,000 steps. The inference launcher does not seed the sampler (`DEVO_EVAL_SEED=none`).

```bash
SEED=42 bash pipeline/morphogen/training/run_ft_hoct_morphogen1980_v3.sh
SEED=7 STEPS=10000 bash pipeline/morphogen/training/run_ft_hoct_morphogen1980_v3.sh
SEED=13 STEPS=10000 bash pipeline/morphogen/training/run_ft_hoct_morphogen1980_v3.sh
for s in 42 7 13; do SEED=$s STEP=010000 bash pipeline/morphogen/inference/run_eval_morphogen1980_v3.sh; done
```

- **Inputs:** deployed zarrs and condition table (steps 5 and 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), stage tables
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/deployed/output_hoct_symdrop_morphogen1980_v3_scratch[_s7|_s13]/model_step010000.pt`,
  `deployed/results_hoct_morph1980_v3_scratch[_s7|_s13]/step010000/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_ft_hoct_morphogen1980_v3.sh`](../pipeline/morphogen/training/run_ft_hoct_morphogen1980_v3.sh),
  [`pipeline/morphogen/inference/run_eval_morphogen1980_v3.sh`](../pipeline/morphogen/inference/run_eval_morphogen1980_v3.sh)
- **Resources:** training: 1 GPU, 24 CPUs, 96 GB, 21 min for 10,000 steps; inference: 1 GPU, about 5 min

## Step 5. Train STATE and predict the held-out cells

The launcher checks pykeops and geomloss, builds the STATE training data from the deployed zarrs, trains with
`state tx train` (cell set length 256, batch 32, 8,000 steps, `training.train_seed` = `SEED`) and predicts the test rows in
the row order of the Devo output. The perturbation feature of a cocktail is the vector of its six doses, each as
`log10(1 + dose) / log10(1 + largest dose of the factor)`. STATE receives the plate as `cell_type` and the induction
background as `batch`. The prediction is read from the latent output of the model (`STATE_USE_LATENT=1`), which is the gene
space for `embed_key=X_hvg`.

```bash
for s in 42 7 13; do SEED=$s bash pipeline/morphogen/training/run_state_morph1980_v3.sh; done   # needs STATE_ENV_BIN
```

- **Inputs:** deployed zarrs (step 6 of [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md))
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/deployed/state_morph1980_v3[_s7|_s13]/` (data, run, checkpoints),
  `deployed/results_state_morph1980_v3[_s7|_s13]/step000000/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_state_morph1980_v3.sh`](../pipeline/morphogen/training/run_state_morph1980_v3.sh),
  [`pipeline/morphogen/data_prep/make_state_morphogen1980_v3.py`](../pipeline/morphogen/data_prep/make_state_morphogen1980_v3.py),
  [`pipeline/morphogen/inference/state_morphogen_infer.py`](../pipeline/morphogen/inference/state_morphogen_infer.py),
  [`pipeline/morphogen/lib/keops_geomloss_preflight.py`](../pipeline/morphogen/lib/keops_geomloss_preflight.py)
- **Resources:** 1 GPU, 16 CPUs, 64 GB; about 3 h per run

## Step 6. Train CellFlow and predict the held-out cells

The launcher sets the library path that JAX needs for the GPU and calls `cellflow_morphogen1980_v3.py`: 50,000 iterations,
batch 1,024, the six scaled log doses as covariates and the plate as the split covariate. Training and inference are two
calls. The CellFlow rows are in `panelB_model_arms.csv` (step 7) and in the marker-program tables; no panel draws them. The
tables label the run of the default seed (`CF_SEED=0`) as `CellFlow s42`.

```bash
bash pipeline/morphogen/training/run_cellflow_morph1980_v3.sh              # needs CELLFLOW_ENV
CF_INFER=1 bash pipeline/morphogen/training/run_cellflow_morph1980_v3.sh
# another seed <s>: add CF_SEED=<s> CF_OUT_DIR=$DEVO_PAPER_WORK/morphogen/deployed/cellflow_morph1980_v3_ckpt_s<s>
#                   CF_PRED_DIR=$DEVO_PAPER_WORK/morphogen/deployed/results_cellflow_morph1980_v3_s<s>/step000000
```

- **Inputs:** deployed zarrs (step 6 of [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md))
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/deployed/cellflow_morph1980_v3_ckpt[_s7|_s13]/`,
  `deployed/results_cellflow_morph1980_v3[_s7|_s13]/step000000/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_cellflow_morph1980_v3.sh`](../pipeline/morphogen/training/run_cellflow_morph1980_v3.sh),
  [`pipeline/morphogen/training/cellflow_morphogen1980_v3.py`](../pipeline/morphogen/training/cellflow_morphogen1980_v3.py)
- **Resources:** 1 GPU, 14 CPUs, 128 GB; 13 min for training

## Step 7. Compute the response R2 of the runs of steps 4 to 6 and of the model-free arms

This script defines the score of all bar panels. A well is a (cocktail, plate) group of the test set with at least 40 cells
and with every single-factor component measured on the plate; the deployed split has 162 held-out wells. The cells of a well
are split in two halves (seed 0). The response of a half is the mean of its treated cells minus the mean of its paired
control cells. The 50 genes with the largest absolute measured response are selected on half A. The response R2 is
`1 - SS_res / SS_tot` of the prediction against the measured response of half B on these genes; the predicted response uses
the generated cells of half B. The model-free arms are scored on the same genes: `additive` (sum of the single-factor
responses of the same plate), `additive x k` (the sum multiplied by one factor k fitted on the training combinations),
`Linear`, `train-mean`, `copy control` (no response) and `ceiling` (measured response of half A). The other scorers import
the functions of this script.

```bash
python pipeline/morphogen/lib/score_model_arms_v3.py
```

- **Inputs:** predictions of steps 4 to 6, `morphogen_adata_panel1980_processed.h5ad`, `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/design/panelB_model_arms.csv`
- **Scripts:** [`pipeline/morphogen/lib/score_model_arms_v3.py`](../pipeline/morphogen/lib/score_model_arms_v3.py),
  [`pipeline/morphogen/lib/panel_a_design_matrix.py`](../pipeline/morphogen/lib/panel_a_design_matrix.py),
  [`pipeline/morphogen/lib/panel_b_unseen_combo_v3.py`](../pipeline/morphogen/lib/panel_b_unseen_combo_v3.py)
- **Resources:** 29 s for 12 run folders

## Step 8. Score every Devo run on the deployed split

`score_deployed.py` scores the 12 runs of step 3 and the 3 runs of step 4 with the functions of `score_fold.py`, after an
assertion that the run of seed 42 of step 4 gives the rows of step 7. The model-free arms are written once with
`run = nulls`. The script adds the class of each cocktail from `configs/m2_cocktail_class.csv`: `known_set` (the set of
factors of the cocktail occurs among the 55 training cocktails, at other doses; 71 cocktails) or `new_set` (it does not; 28
cocktails). `summarize.py` writes the median per run and class and paired Wilcoxon tests per well between pairings and
between spaces.

```bash
python pipeline/morphogen/scoring/score_deployed.py
python pipeline/morphogen/scoring/summarize.py
```

- **Inputs:** predictions of steps 3 and 4, `train_cocktails_from_train_zarr.txt`,
  [`pipeline/morphogen/configs/m2_cocktail_class.csv`](../pipeline/morphogen/configs/m2_cocktail_class.csv) (columns `cocktail`,
  `class`), `panelB_model_arms.csv` (step 7)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/ot_pairing/morph/results/scores_deployed.csv`, `medians.csv`, `paired.csv` (in the
  repository: `source_data/morphogen/ot_pairing/morph/results/`)
- **Scripts:** [`pipeline/morphogen/scoring/score_deployed.py`](../pipeline/morphogen/scoring/score_deployed.py),
  [`pipeline/morphogen/scoring/score_fold.py`](../pipeline/morphogen/scoring/score_fold.py) (imported),
  [`pipeline/morphogen/scoring/summarize.py`](../pipeline/morphogen/scoring/summarize.py)
- **Resources:** 8 CPUs, 32 GB; 3 min 34 s and 1 s

## Step 9. Score STATE and the nearest-dose copy on the deployed split

`deployed_copy.py` scores STATE (3 seeds), the runs of step 4 and the arm `nearest-dose copy`. For a test well, the candidates
of the copy are the training cocktails with the same set of factors that are measured on the same plate with at least 40
cells. The distance is the sum over the factors of the absolute difference of log10 dose. The prediction is the measured
response of the nearest candidate (ties are averaged). The arm is not defined for a well without a candidate, which is the
case for every `new_set` well. Every model row is asserted equal to the row of step 7. `summarize_copy.py` writes medians
per arm and class and paired tests.

```bash
python pipeline/morphogen/scoring/deployed_copy.py
python pipeline/morphogen/scoring/summarize_copy.py
```

- **Inputs:** predictions of steps 4 and 5, `panelB_model_arms.csv` (step 7), `train_cocktails_from_train_zarr.txt`,
  `configs/m2_cocktail_class.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_dose/deployed_copy/results/scores_deployed_copy.csv`, `copy_coverage.csv`,
  `medians.csv`, `paired.csv` (in the repository: `source_data/morphogen/morph_dose/deployed_copy/results/`)
- **Scripts:** [`pipeline/morphogen/scoring/deployed_copy.py`](../pipeline/morphogen/scoring/deployed_copy.py),
  [`pipeline/morphogen/scoring/summarize_copy.py`](../pipeline/morphogen/scoring/summarize_copy.py)
- **Resources:** 8 CPUs, 32 GB; 1 min 51 s and 1 s

## Step 10. Draw Figure 4B

The panel has two axes. Left: held-out cocktails whose factor set occurs in training at other doses (`known_set`, 122 wells).
Right: held-out cocktails whose factor set is absent from training (`new_set`, 40 wells). A bar is the mean of the response
R2 over wells and the error bar is the s.e.m. over wells. Devo (runs `random_s42`, `random_s7`, `random_s13`) and STATE are
the mean of three seeds per well. Additive is the arm `additive x k`. 1-NN dose is the arm `nearest-dose copy`; it exists
for 111 of the 122 wells of the left axis. The value above a bracket is the P value of a two-sided paired Wilcoxon signed-rank
test against Devo over wells. The script computes no score. It asserts that its medians and tests agree with `medians.csv`
and `paired.csv`, and writes the plotted and tested numbers to `stats_4B.csv`.

![Figure 4B](img/Figure4/fig4b_response_r2.png)

```bash
python code/morphogen/make_fig4_morph.py 4B
```

- **Inputs:** `source_data/morphogen/ot_pairing/morph/results/scores_deployed.csv`, `medians.csv` (step 8);
  `source_data/morphogen/morph_dose/deployed_copy/results/scores_deployed_copy.csv`, `medians.csv`, `paired.csv` (step 9)
- **Outputs:** `panels/Figure4/fig4b_response_r2.pdf`, `panels/Figure4/stats_4B.csv`
- **Scripts:** [`code/morphogen/make_fig4_morph.py`](../code/morphogen/make_fig4_morph.py)

## Notes

- `configs/m2_cocktail_class.csv` is an input file that no script of the repository produces. Its column `class` follows the
  rule of step 8 for all 99 held-out cocktails.
- The inference of step 4 has no sampler seed. A new run of step 4 gives another draw of the generated cells of these runs.
  The inference of step 3 is seeded.
- STATE and CellFlow training depend on the GPU and on the library versions. A new training run is not expected to give the
  same numbers to the last digit.
- The script writes the axis titles "Known sets, new doses" and "New sets". The assembled figure names them "New doses" and
  "New Combo".
<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md) | Next: [Morphogen screen: transfer between induction backgrounds](4a_03_morphogen_background_transfer.md)
