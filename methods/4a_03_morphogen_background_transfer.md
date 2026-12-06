<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md) | Next: [Morphogen screen: cross-validation over factor sets](4a_04_morphogen_cross_validation.md)
# Morphogen screen: transfer between induction backgrounds

**Results section:** Devo predicts the response to untested morphogen combinations  
**Paragraph of the main text:** "We trained Devo on a combinatorial morphogen screen in iPSC-derived induced neurons ..."  
**Figures:** S10B

The same cocktail was applied to cells with NGN2 induction (iGlut neurons) and to cells with ASCL1 induction (iGABA neurons).
This page asks whether Devo predicts the response to a cocktail in one induction background when the cocktail is in
training only in the other background. The inputs are the expression matrix and the condition table of
[gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md) and the table of scorable wells of
step 1 of [cross-validation over factor sets](4a_04_morphogen_cross_validation.md). Steps 1 and 2 define the hold-out groups
and build their zarrs. Steps 3 and 4 train Devo and STATE on each hold-out. Step 5 computes the response R2, and step 6
draws Figure S10B. The model recipes and the score are those of
[held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md).

## Step 1. Assign the shared cocktails to five hold-out groups

The script selects the multi-factor cocktails that have at least one scorable well in each induction background (a well with
at least 40 cells and with every single-factor component measured on the same plate). It splits these cocktails into 5
groups, stratified by the presence of FGF8 and balanced on the number of scorable wells in both backgrounds (random
restarts with seed 0). The same groups are used for both directions, so each shared cocktail is held out once per direction.

```bash
python pipeline/morphogen/data_prep/make_bg_folds.py
```

- **Inputs:** `$DEVO_PAPER_WORK/morphogen/morph_cv/folds/multi_wells.csv` (step 1 of
  [cross-validation over factor sets](4a_04_morphogen_cross_validation.md))
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_bg/folds/bg_fold_assignment.csv`, `bg_fold_summary.csv`
- **Scripts:** [`pipeline/morphogen/data_prep/make_bg_folds.py`](../pipeline/morphogen/data_prep/make_bg_folds.py)
- **Resources:** 2 s

## Step 2. Build the train and test zarr of each hold-out

There are 10 hold-outs: 2 directions x 5 groups. `DIR=NGN2_to_ASCL1` tests on the ASCL1 plates and `DIR=ASCL1_to_NGN2` tests
on the NGN2 plates. The test zarr holds the cocktails of group `FOLD` on every plate of the target background. All other
(cocktail, plate) groups of the kept plates are training, so the held-out cocktails are in training on the plates of the
source background. Processing, pairing within the plate and the numbers of rows (800 pairs per training group, at most 400
cells per test group, seed 0) are those of the deployed split. `verify_bg_zarr.py` checks that the held-out groups are the
test set, that they are absent from training, and that the same cocktails are in training in the source background.

```bash
for d in NGN2_to_ASCL1 ASCL1_to_NGN2; do for k in 0 1 2 3 4; do
  DIR=$d FOLD=$k python pipeline/morphogen/data_prep/build_bg_zarr.py
  python pipeline/morphogen/data_prep/verify_bg_zarr.py $d $k
done; done
```

- **Inputs:** `bg_fold_assignment.csv` (step 1), `morphogen_adata_panel1980_processed.h5ad` (step 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_bg/data/<DIR>_fold<k>/morphogen_train_<DIR>_fold<k>.zarr`,
  `morphogen_test_<DIR>_fold<k>.zarr`
- **Scripts:** [`pipeline/morphogen/data_prep/build_bg_zarr.py`](../pipeline/morphogen/data_prep/build_bg_zarr.py),
  [`pipeline/morphogen/data_prep/verify_bg_zarr.py`](../pipeline/morphogen/data_prep/verify_bg_zarr.py)
- **Resources:** 16 CPUs, 64 GB; 23 min per build

## Step 3. Train Devo on each hold-out and generate its test cells

The launcher trains Devo from random initialization with the recipe of the deployed split (10,000 steps, learning rate 1e-4,
batch 256, gene space, random pairing) and generates the cells of the test zarr with `model_step010000.pt` (sampler seed 0).
There are 30 runs: 2 directions x 5 groups x 3 seeds.

```bash
for s in 42 7 13; do for d in NGN2_to_ASCL1 ASCL1_to_NGN2; do for k in 0 1 2 3 4; do
  DIR=$d FOLD=$k SEED=$s bash pipeline/morphogen/training/run_devo_bg.sh
done; done; done
```

- **Inputs:** zarrs of step 2, condition table (step 5 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), stage tables
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_bg/devo/output_hoct_symdrop_morph_bg_<DIR>_fold<k>[_s<seed>]/model_step010000.pt`,
  `devo/results_<DIR>_fold<k>[_s<seed>]/step010000/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_devo_bg.sh`](../pipeline/morphogen/training/run_devo_bg.sh) (calls
  `training/train_otv4_ar_hoct.py`, `inference/eval_fm_morphogen.py` and `lib/check_gf_table.py`)
- **Resources:** 1 GPU, 12 CPUs, 48 GB; up to 1 h 5 min per run

## Step 4. Train STATE on each hold-out and predict its test cells

The launcher uses the STATE recipe of the deployed split (8,000 steps, cell set length 256, batch 32). The paper uses one
seed (42) for STATE in this test, which gives 10 runs. The launcher writes a checkpoint every 1,000 steps and resumes from
the newest one after an interrupted job (`STATE_KEEP_ALL_CKPTS=1`, see [data and software](4a_00_data_and_software.md)).

```bash
for d in NGN2_to_ASCL1 ASCL1_to_NGN2; do for k in 0 1 2 3 4; do
  DIR=$d FOLD=$k bash pipeline/morphogen/training/run_state_bg.sh        # needs STATE_ENV_BIN
done; done
```

- **Inputs:** zarrs of step 2
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_bg/state/<DIR>_fold<k>/pred/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_state_bg.sh`](../pipeline/morphogen/training/run_state_bg.sh) (calls
  `data_prep/make_state_morphogen1980_v3.py`, `inference/state_morphogen_infer.py` and `lib/keops_geomloss_preflight.py`)
- **Resources:** 1 GPU, 16 CPUs, 64 GB; up to 4 h 17 min per run

## Step 5. Compute the response R2 of each hold-out and join the tables

`score_bg.py` scores Devo and STATE on one hold-out and seed with the response R2 of step 7 of
[held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md). The model-free arms are computed again
from the training wells of the hold-out, because a held-out cocktail is in training in one background only. One arm is added:
`background-blind`, the measured response of the same cocktail in the other background (mean over the plates of the source
background), applied to the control of the target plate. `VALIDATE=1` applies the same code to the deployed split and
requires equality with `panelB_model_arms.csv` (tolerance 1e-6). `summarize_bg.py` joins the 30 score files, averages each
well over seeds (rows `seed-mean`) and writes medians and paired Wilcoxon tests. Its default of `SEEDS` is 42; the paper
uses `SEEDS=42,7,13`.

```bash
VALIDATE=1 python pipeline/morphogen/scoring/score_bg.py
for s in 42 7 13; do for d in NGN2_to_ASCL1 ASCL1_to_NGN2; do for k in 0 1 2 3 4; do
  DIR=$d FOLD=$k SEED=$s python pipeline/morphogen/scoring/score_bg.py
done; done; done
SEEDS=42,7,13 python pipeline/morphogen/scoring/summarize_bg.py
```

- **Inputs:** predictions of steps 3 and 4, `bg_fold_assignment.csv` (step 1), `morphogen_adata_panel1980_processed.h5ad`;
  for `VALIDATE=1`: `panelB_model_arms.csv` and the runs of step 4 of
  [held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_bg/results/scores_<DIR>_fold<k>[_s<seed>].csv`, `scores_all.csv`,
  `paired.csv`, `medians.csv` (in the repository: `source_data/morphogen/morph_bg/results/scores_all.csv`, `paired.csv`)
- **Scripts:** [`pipeline/morphogen/scoring/score_bg.py`](../pipeline/morphogen/scoring/score_bg.py),
  [`pipeline/morphogen/scoring/summarize_bg.py`](../pipeline/morphogen/scoring/summarize_bg.py),
  [`pipeline/morphogen/lib/score_model_arms_v3.py`](../pipeline/morphogen/lib/score_model_arms_v3.py) (imported)
- **Resources:** 8 CPUs, 32 GB; 15 to 18 s per hold-out and seed; 3 s for the join

## Step 6. Draw Figure S10B

Left: cocktails held out in iGlut neurons and present in training in iGABA neurons (82 wells). Right: the opposite direction
(75 wells). A bar is the mean of the response R2 over wells and the error bar is the s.e.m. over wells. Devo is the mean of
three seeds per well; STATE is seed 42. Additive is the arm `additive x k`. Copy is the arm `background-blind`. The P values
(two-sided paired Wilcoxon signed-rank test against Devo over wells) are read from `paired.csv` (rows `seed == seed-mean`,
`subset == all`). The script writes the plotted and tested numbers to `stats_S10B.csv`.

![Figure S10B](img/FigureS10/figS10b_induction_background.png)

```bash
python code/morphogen/make_fig4_morph.py S10B
```

- **Inputs:** `source_data/morphogen/morph_bg/results/scores_all.csv`, `paired.csv` (step 5)
- **Outputs:** `panels/FigureS10/figS10b_induction_background.pdf`, `panels/FigureS10/stats_S10B.csv`
- **Scripts:** [`code/morphogen/make_fig4_morph.py`](../code/morphogen/make_fig4_morph.py)
<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md) | Next: [Morphogen screen: cross-validation over factor sets](4a_04_morphogen_cross_validation.md)
