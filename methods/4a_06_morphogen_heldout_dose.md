<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: marker programs of known morphogen biology](4a_05_morphogen_marker_programs.md) | Next: [Zebrafish knockout atlas: data and software](4b_00_data_and_software.md)
# Morphogen screen: a dose level that is absent from training

**Results section:** Devo predicts the response to untested morphogen combinations  
**Paragraph of the main text:** "Together, these results show that Devo predicts the transcriptional response to morphogen combinations ..."  
**Figures:** S10F

The earlier pages test new combinations of doses and of factors, but every dose level of every factor is present in
training. This page states the limit of the model: one dose level of one factor is removed from every training cocktail, and
all cocktails with this level are tested. There are three cases: SHH at 150, RA at 100 and SHH at 500 (`CASE=SHH:150`,
`RA:100`, `SHH:500`; folder tags `shh150`, `ra100`, `shh500`). The inputs are the expression matrix and the condition table
of [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md). Step 1 counts the wells per dose
level, from which the cases were chosen. Steps 2 and 3 build the zarrs and the condition tables of each case. Steps 4 and 5
train Devo and STATE. Step 6 computes the response R2 with model-free arms that are adapted to an unseen dose, and step 7
draws Figure S10F.

## Step 1. Count wells and cells per dose level

The script counts the wells (cocktail, plate, at least 40 cells) and the cells per (factor, dose level) on the kept plates.
The three cases were chosen from this table. No later script reads it.

```bash
python pipeline/morphogen/data_prep/dose_inventory.py
```

- **Inputs:** `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_dose/cases/inventory.csv`, `wells_all.csv`
- **Scripts:** [`pipeline/morphogen/data_prep/dose_inventory.py`](../pipeline/morphogen/data_prep/dose_inventory.py)
- **Resources:** 2 s

## Step 2. Build the zarrs of each case

`build_case_zarr.py` puts every cocktail whose dose of the factor equals the held-out level into the test zarr (single-factor
cocktails and combinations). All other cocktails of the kept plates are training. The script asserts that the level is
absent from training. Pairing and numbers of rows are those of the deployed split (800 pairs per training group, at most 400
cells per test group, seed 0). The other three calls build the OT-paired training zarr and the latent basis of the case with
the method of steps 1 and 2 of [held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md) (epsilon
0.02, PCA with 200 components). Only the arm `Devo lat` of step 4 uses them; Figure S10F does not draw this arm.

```bash
for c in SHH:150 RA:100 SHH:500; do
  export CASE=$c
  python pipeline/morphogen/data_prep/build_case_zarr.py
  MODE=prep python pipeline/morphogen/data_prep/build_case_ot.py
  MODE=draw EPS=0.02 python pipeline/morphogen/data_prep/ot_couple_case.py     # OT environment
  MODE=write python pipeline/morphogen/data_prep/build_case_ot.py
  MODE=basis python pipeline/morphogen/data_prep/build_case_ot.py
done
```

- **Inputs:** `morphogen_adata_panel1980_processed.h5ad` (step 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_dose/data/<tag>/train_random.zarr`, `test.zarr`, `rows_random.npz`,
  `rows_test.npz`, `prep.npz`, `ot_choice.npz`, `train_ot.zarr`, `rows_ot.npz`, `basis.npz`
- **Scripts:** [`pipeline/morphogen/data_prep/build_case_zarr.py`](../pipeline/morphogen/data_prep/build_case_zarr.py),
  [`pipeline/morphogen/data_prep/build_case_ot.py`](../pipeline/morphogen/data_prep/build_case_ot.py),
  [`pipeline/morphogen/data_prep/ot_couple_case.py`](../pipeline/morphogen/data_prep/ot_couple_case.py)
- **Resources:** 16 CPUs, 64 GB; 1 h 13 min to 1 h 16 min per case

## Step 3. Write the condition tables for the held-out dose level

The condition row of a cocktail holds, per factor, the presence, the scaled log dose `s`, `s²` and a one-hot code of the
dose level (step 5 of [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)). The one-hot
position of the held-out level is never active in training. `make_gf_variants.py` writes two tables that change only the
rows of the held-out cocktails. `cont` sets this one-hot position to 0 and changes nothing else, so the model receives the
dose only as the numbers `s` and `s²`. `soft` moves the removed value to the neighbouring training levels, in proportion to
the position in log10 dose. The unchanged table is called `table`. Figure S10F uses `cont`. `verify_case.py` checks all
files of the case before training.

```bash
for c in SHH:150 RA:100 SHH:500; do
  CASE=$c python pipeline/morphogen/data_prep/make_gf_variants.py
  CASE=$c python pipeline/morphogen/data_prep/verify_case.py
done
```

- **Inputs:** `DOSE_embeddings_growth_factor.tsv` (step 5 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md)), files of the case (step 2)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_dose/data/<tag>/gf_cont.tsv`, `gf_soft.tsv`, `gf_variants.json`
- **Scripts:** [`pipeline/morphogen/data_prep/make_gf_variants.py`](../pipeline/morphogen/data_prep/make_gf_variants.py),
  [`pipeline/morphogen/data_prep/verify_case.py`](../pipeline/morphogen/data_prep/verify_case.py)
- **Resources:** check of the case: 4 CPUs, 16 GB; 16 to 18 min

## Step 4. Train Devo on each case and generate its test cells

The launcher trains Devo from random initialization (10,000 steps, learning rate 1e-4, batch 256). `ARM=gene` is the model
of the figures: gene space, random pairs (`train_random.zarr`). `ARM=lat` is the latent model with OT pairs
(`train_ot.zarr`, basis of the case). The training entry point is `train_otv4_ar_hoct_atomic.py`, which writes each
checkpoint file atomically and resumes from the newest step that can be loaded. Inference runs three times on the same test
zarr with `model_step010000.pt` (sampler seed 0), once per condition table of step 3 (`table`, `cont`, `soft`). There are 18
runs: 3 cases x 2 arms x 3 seeds.

```bash
for c in SHH:150 RA:100 SHH:500; do for a in gene lat; do for s in 42 7 13; do
  CASE=$c ARM=$a SEED=$s bash pipeline/morphogen/training/run_devo_case.sh
done; done; done
```

- **Inputs:** files of the case (steps 2 and 3), condition table, stage tables
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_dose/devo/output_mdo_<tag>_<ARM>_s<SEED>/model_step010000.pt`,
  `devo/results_mdo_<tag>_<ARM>_s<SEED>/<table|cont|soft>/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_devo_case.sh`](../pipeline/morphogen/training/run_devo_case.sh),
  [`pipeline/morphogen/training/train_otv4_ar_hoct_atomic.py`](../pipeline/morphogen/training/train_otv4_ar_hoct_atomic.py)
  (the launcher also calls `inference/eval_fm_morphogen.py` and `lib/check_gf_table.py`)
- **Resources:** 1 GPU, 12 CPUs, 48 GB; up to 1 h 7 min per run

## Step 5. Train STATE on each case and predict its test cells

The launcher uses the STATE recipe of the deployed split (8,000 steps, cell set length 256, batch 32) with one seed (42).
The dose feature of a factor is `log10(1 + dose) / log10(1 + largest training dose)`, so an unseen dose is a new point on a
continuous axis. The value is above 1 when the held-out level is the largest dose of the factor (SHH at 500). The launcher
writes a checkpoint every 1,000 steps and resumes from the newest one after an interrupted job.

```bash
for c in SHH:150 RA:100 SHH:500; do CASE=$c bash pipeline/morphogen/training/run_state_case.sh; done   # needs STATE_ENV_BIN
```

- **Inputs:** `train_random.zarr` and `test.zarr` of the case (step 2)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_dose/state/<tag>_s42/pred/morphogen_test_{generated,true,ctrl}_adata.h5ad`
- **Scripts:** [`pipeline/morphogen/training/run_state_case.sh`](../pipeline/morphogen/training/run_state_case.sh) (calls
  `data_prep/make_state_morphogen1980_v3.py`, `inference/state_morphogen_infer.py` and `lib/keops_geomloss_preflight.py`)
- **Resources:** 1 GPU, 16 CPUs, 64 GB; 2 h 39 min to 3 h per run

## Step 6. Compute the response R2 of each case and summarize

`score_case.py` scores Devo (2 arms x 3 seeds x 3 condition tables) and STATE with the response R2 of step 7 of
[held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md). The model-free arms are adapted,
because the single-factor response at the held-out level is not in training. In `additive` and `additive x k`, this response
is interpolated linearly in log10 dose between the nearest lower and the nearest higher training dose of the same plate; it
is extrapolated from the two highest training doses when the level is above all training doses. `nearest-dose copy` is the
measured response of the same cocktail with the factor at the nearest training dose on the same plate; it is not defined
when no such cocktail exists. `summarize_dose.py` averages each well over seeds and writes medians and paired Wilcoxon tests
per case and pooled, for all wells and by induction background.

```bash
for c in SHH:150 RA:100 SHH:500; do CASE=$c python pipeline/morphogen/scoring/score_case.py; done
python pipeline/morphogen/scoring/summarize_dose.py
```

- **Inputs:** predictions of steps 4 and 5, files of the case (step 2), `morphogen_adata_panel1980_processed.h5ad`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morph_dose/results/scores_<tag>.csv`, `wells_<tag>.csv`, `medians.csv`,
  `paired.csv` (in the repository: `source_data/morphogen/morph_dose/results/`)
- **Scripts:** [`pipeline/morphogen/scoring/score_case.py`](../pipeline/morphogen/scoring/score_case.py),
  [`pipeline/morphogen/scoring/summarize_dose.py`](../pipeline/morphogen/scoring/summarize_dose.py),
  [`pipeline/morphogen/lib/score_model_arms_v3.py`](../pipeline/morphogen/lib/score_model_arms_v3.py) (imported)
- **Resources:** 8 CPUs, 32 GB; 28 to 34 s per case; 16 s for the summary

## Step 7. Draw Figure S10F

The panel shows the three cases: RA 100 (24 wells; 1-NN dose is defined for 16 wells), SHH 150 (24 wells) and SHH 500 (45
wells). A bar is the mean of the response R2 over wells and the error bar is the s.e.m. over wells. Devo is the mean of three
seeds per well for `ARM=gene` with the condition table `cont` (arm names `Devo gene s{42,7,13} cont`). STATE is seed 42.
1-NN dose is the arm `nearest-dose copy` and Additive is the arm `additive x k`. No P value is drawn. The script asserts
that its medians equal `medians.csv`; it copies the paired tests of `paired.csv` to `stats_S10F.csv`.

![Figure S10F](img/FigureS10/figS10f_unseen_dose.png)

```bash
python code/morphogen/make_fig4_morph.py S10F
```

- **Inputs:** `source_data/morphogen/morph_dose/results/scores_ra100.csv`, `scores_shh150.csv`, `scores_shh500.csv`,
  `medians.csv`, `paired.csv` (step 6)
- **Outputs:** `panels/FigureS10/figS10f_unseen_dose.pdf`, `panels/FigureS10/stats_S10F.csv`
- **Scripts:** [`code/morphogen/make_fig4_morph.py`](../code/morphogen/make_fig4_morph.py)

## Notes

- The score tables hold the arm `Devo lat` and the condition tables `table` and `soft`. The panel does not draw them.
<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: marker programs of known morphogen biology](4a_05_morphogen_marker_programs.md) | Next: [Zebrafish knockout atlas: data and software](4b_00_data_and_software.md)
