<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: transfer between induction backgrounds](4a_03_morphogen_background_transfer.md) | Next: [Morphogen screen: marker programs of known morphogen biology](4a_05_morphogen_marker_programs.md)
# Morphogen screen: cross-validation over factor sets

**Results section:** Devo predicts the response to untested morphogen combinations  
**Paragraph of the main text:** "To test combinations of factors that had never been applied together, we performed five-fold cross-validation over the sets of factors ..."  
**Figures:** S10C

In the deployed split most held-out cocktails have a set of factors that occurs in training at other doses. This page tests
sets of factors that are absent from training: the 20 sets of two or more factors are assigned to 5 folds, and all
cocktails of a set are held out together. The control and all single-factor cocktails stay in training in every fold. The
inputs are the expression matrix, the condition table and the list of the training cocktails of
[gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md). Step 1 makes the folds and step 2
their zarrs. Steps 3 and 4 train Devo and STATE on each fold with the recipes of
[held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md). Step 5 computes the response R2, and
step 6 draws Figure S10C, which separates the combinations with FGF8 from the combinations without FGF8.

## Step 1. Assign the factor sets to five folds

The pool is the 154 cocktails of the kept plates. Every cocktail with two or more factors is grouped by its set of factors
(20 sets), and the sets are assigned to 5 folds. The assignment is found by a random search with seed 0 that balances the
number of scorable wells per fold, the number of wells with FGF8, and the number of wells per factor (weights in the
script). A scorable well has at least 40 cells and every single-factor component measured on the same plate. The script also
writes the table of scorable wells `multi_wells.csv`, which
[transfer between induction backgrounds](4a_03_morphogen_background_transfer.md) reads.

```bash
python pipeline/morphogen/data_prep/make_folds.py
```

- **Inputs:** `morphogen_adata_meta.csv`, `train_cocktails_from_train_zarr.txt` (step 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md); used for the column
  `in_deployed_train`)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_cv/folds/fold_assignment.csv`, `factor_sets.csv`, `multi_wells.csv`,
  `fold_summary.csv`
- **Scripts:** [`pipeline/morphogen/data_prep/make_folds.py`](../pipeline/morphogen/data_prep/make_folds.py)
- **Resources:** 10 s

## Step 2. Build the train and test zarr of each fold

For fold `k`, training holds the control, all single-factor cocktails and the multi-factor cocktails of the other folds. The
test zarr holds the cocktails of fold `k`. The script asserts that no factor set of the test cocktails is in training.
Processing, pairing within the plate and the numbers of rows (800 pairs per training group, at most 400 cells per test
group, seed 0) are those of the deployed split. `verify_fold_zarr.py` checks the shapes, the cocktail sets against the fold
assignment and the pairing within the plate.

```bash
for k in 0 1 2 3 4; do
  FOLD=$k python pipeline/morphogen/data_prep/build_fold_zarr.py
  python pipeline/morphogen/data_prep/verify_fold_zarr.py $k
done
```

- **Inputs:** `fold_assignment.csv` (step 1), `morphogen_adata_panel1980_processed.h5ad` (step 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_cv/data/fold<k>/morphogen_train_fold<k>.zarr`, `morphogen_test_fold<k>.zarr`
- **Scripts:** [`pipeline/morphogen/data_prep/build_fold_zarr.py`](../pipeline/morphogen/data_prep/build_fold_zarr.py),
  [`pipeline/morphogen/data_prep/verify_fold_zarr.py`](../pipeline/morphogen/data_prep/verify_fold_zarr.py)
- **Resources:** 16 CPUs, 64 GB; 19 min per build

## Step 3. Train Devo on each fold and generate its test cells

The launcher trains Devo from random initialization with the recipe of the deployed split (10,000 steps, learning rate 1e-4,
batch 256, gene space, random pairing) and generates the cells of the test zarr of the fold with `model_step010000.pt`
(sampler seed 0). There are 15 runs: 5 folds x 3 seeds.

```bash
for s in 42 7 13; do for k in 0 1 2 3 4; do
  FOLD=$k SEED=$s bash pipeline/morphogen/training/run_devo_fold.sh
done; done
```

- **Inputs:** zarrs of step 2, condition table (step 5 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), stage tables
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_cv/devo/results_fold<k>[_s<seed>]/step010000/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_devo_fold.sh`](../pipeline/morphogen/training/run_devo_fold.sh) (calls
  `training/train_otv4_ar_hoct.py`, `inference/eval_fm_morphogen.py` and `lib/check_gf_table.py`)
- **Resources:** 1 GPU, 12 CPUs, 48 GB; about 1 h per run

## Step 4. Train STATE on each fold and predict its test cells

The launcher uses the STATE recipe of the deployed split (8,000 steps, cell set length 256, batch 32,
`training.train_seed` = `SEED`). There are 15 runs. The launcher writes a checkpoint every 1,000 steps and resumes from the
newest one after an interrupted job (`STATE_KEEP_ALL_CKPTS=1`, see [data and software](4a_00_data_and_software.md)).

```bash
for s in 42 7 13; do for k in 0 1 2 3 4; do
  FOLD=$k SEED=$s bash pipeline/morphogen/training/run_state_fold.sh     # needs STATE_ENV_BIN
done; done
```

- **Inputs:** zarrs of step 2
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_cv/state/fold<k>[_s<seed>]/pred/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_state_fold.sh`](../pipeline/morphogen/training/run_state_fold.sh) (calls
  `data_prep/make_state_morphogen1980_v3.py`, `inference/state_morphogen_infer.py` and `lib/keops_geomloss_preflight.py`)
- **Resources:** 1 GPU, 16 CPUs, 64 GB; 3 h 8 min to 3 h 17 min per run

## Step 5. Compute the response R2 of each fold and join the tables

`score_fold.py` scores Devo and STATE on one fold and seed with the response R2 of step 7 of
[held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md). The model-free arms are computed again
from the training set of the fold: the factor k of `additive x k`, `train-mean` and `Linear` depend on the training
cocktails. `VALIDATE=1` applies the same code to the deployed split and requires equality with `panelB_model_arms.csv`
(tolerance 1e-6). `summarize_cv.py` joins the 15 score files, asserts that every seed scores the same 228 wells, averages
each well over seeds (rows `seed-mean`), and writes medians and paired Wilcoxon tests for all wells and for the strata
`FGF8+` and `FGF8-`.

```bash
VALIDATE=1 python pipeline/morphogen/scoring/score_fold.py
for s in 42 7 13; do for k in 0 1 2 3 4; do
  FOLD=$k SEED=$s python pipeline/morphogen/scoring/score_fold.py
done; done
python pipeline/morphogen/scoring/summarize_cv.py
```

- **Inputs:** predictions of steps 3 and 4, tables of step 1, `morphogen_adata_panel1980_processed.h5ad`; for `VALIDATE=1`:
  `panelB_model_arms.csv` and the runs of step 4 of
  [held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_cv/results/scores_fold<k>[_s<seed>].csv`, `scores_all.csv`, `paired.csv`,
  `medians_by_seed.csv`, `medians_per_fold.csv` (in the repository: `source_data/morphogen/morph_cv/results/scores_all.csv`,
  `paired.csv`)
- **Scripts:** [`pipeline/morphogen/scoring/score_fold.py`](../pipeline/morphogen/scoring/score_fold.py),
  [`pipeline/morphogen/scoring/summarize_cv.py`](../pipeline/morphogen/scoring/summarize_cv.py),
  [`pipeline/morphogen/lib/score_model_arms_v3.py`](../pipeline/morphogen/lib/score_model_arms_v3.py) (imported)
- **Resources:** 8 CPUs, 32 GB; 13 to 37 s per fold and seed; 3 s for the join

## Step 6. Draw Figure S10C

The panel shows the response R2 of the held-out combinations, for combinations with FGF8 (55 wells) and without FGF8 (173
wells). A bar is the mean over wells and the error bar is the s.e.m. over wells. Devo and STATE are the mean of three seeds
per well. Additive is the arm `additive x k`. The P values are from two-sided paired Wilcoxon signed-rank tests against
Devo over wells; the script computes them and asserts that they equal the rows of `paired.csv`. It writes the plotted and
tested numbers to `stats_S10C.csv`.

![Figure S10C](img/FigureS10/figS10c_leave_factor_set_out.png)

```bash
python code/morphogen/make_fig4_morph.py S10C
```

- **Inputs:** `source_data/morphogen/morph_cv/results/scores_all.csv` (columns `arm`, `seed`, `cocktail`, `plate`, `FGF8`,
  `resp_r2`), `paired.csv` (step 5)
- **Outputs:** `panels/FigureS10/figS10c_leave_factor_set_out.pdf`, `panels/FigureS10/stats_S10C.csv`
- **Scripts:** [`code/morphogen/make_fig4_morph.py`](../code/morphogen/make_fig4_morph.py)
<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: transfer between induction backgrounds](4a_03_morphogen_background_transfer.md) | Next: [Morphogen screen: marker programs of known morphogen biology](4a_05_morphogen_marker_programs.md)
