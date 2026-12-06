<!-- nav -->
[Contents](README.md) | Previous: [Organoid benchmark: Devo models and their predictions](3_02_organoid_benchmark_devo.md) | Next: [Organoid benchmark: scores, accuracy panels and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md)
# Organoid benchmark: Copy, Linear, STATE and CellFlow

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "To evaluate prediction in organoids, we used two published integrated atlases of human organoids ..."  
**Figures:** 3A, S9B, S9C (predictions; the panels are drawn in [scores and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md))

Devo is compared with four methods on the same folds and the same source cells: Copy (the source cells), Linear (a linear
trend of expression over culture days), STATE and CellFlow. This page writes their predictions. The inputs are the
processed atlas files and the trajectory zarrs of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md).
Steps 1 and 2 build the cache of real cells and the Copy and Linear predictions. Steps 3 and 4 train STATE and CellFlow from
random initialization on the training studies of each fold; both launchers end with the inference of step 5. Step 6 applies
the STATE and CellFlow models of the embryo benchmark to the organoid studies without organoid training (Figure S9C). All
predictions go to the folder of the Devo predictions (`$DEVO_PAPER_WORK/organoid_disease/fold/preds/`) and are scored in
[scores and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md).

## Step 1. Cache the real cells of every study and day

For each of the 24 studies, the real cells are read once from the processed atlas file. Per culture day the script stores
the mean expression per cell type (cell types with at least 30 cells), the mean over all cells, the cell counts, and a scaler
with a 50-component PCA and the projected real cells. Every real cell of the day is used (basis `all`). The file name
carries a hash of the atlas file, the normalization, the cell-type column and the basis, so a cache of another setting is
never read. The launcher builds the missing days and then checks that every day is present.

```bash
bash pipeline/organoid_disease/data_prep/fold_bl_build_organoid_cache.sh
```

- **Inputs:** processed atlas files of step 1 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md)
  and the study registry, through `modules/organoid_common.py`
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/organoid_score_cache/<study>_d<day>_all_<hash>.npz` (120 files for the 24 studies)
- **Scripts:** [`pipeline/organoid_disease/data_prep/fold_bl_build_organoid_cache.sh`](../pipeline/organoid_disease/data_prep/fold_bl_build_organoid_cache.sh),
  [`pipeline/organoid_disease/modules/organoid_cache.py`](../pipeline/organoid_disease/modules/organoid_cache.py)
- **Resources:** 8 CPUs, 57 GB peak memory, 8 min for all studies.

## Step 2. Write the Copy and Linear predictions

For each held-out study, Copy is the source cells: frame 0 of the evaluation zarr of the pair (one-step) or of the rollout
(2,500 cells, all-cells basis). Linear adds a per-gene slope times the interval in days to the same cells. The slope is
fitted on the cache of the training studies of the fold that holds the study. Two emissions are written: `ct` (slope of the
source cell type of each cell) and `pop` (one pooled slope). One-step uses `--fit thr15`: the mean velocity of the
adjacent-day pairs of the training studies whose two endpoints lie within 15 days of the endpoints of the predicted
transition; if no pair qualifies, the global fit is used. Rollout uses the global least-squares slope on the culture day
and extrapolates from the first day. The Copy files are also the source cells of STATE and CellFlow (step 5).

```bash
bash pipeline/organoid_disease/inference/fold_bl_run_floors.sh              # all 20 studies
bash pipeline/organoid_disease/inference/fold_bl_run_floors.sh brain_pau    # one study
```

The launcher sets `DEVO_ORG_REAL_BASIS=all DEVO_ORG_EVAL_ALLCELLS=1 DEVO_BL_PREFIX=f5_`.

- **Inputs:** cache of step 1; evaluation zarrs (built on demand by `modules/organoid_make_testzarr.py`)
- **Outputs:** in `$DEVO_PAPER_WORK/organoid_disease/fold/preds/`:
  `pred_f5_{copy,dtlinthr15ct,dtlinthr15pop}_<study>_d<a>_d<b>_unknown.npy` (one-step) and
  `pred_f5_{copy,dtlinct,dtlinpop}_<study>_d<t>_unknown.npy` (rollout); 552 files (92 transitions, 3 predictions, 2 modes)
- **Scripts:** [`pipeline/organoid_disease/inference/fold_bl_run_floors.sh`](../pipeline/organoid_disease/inference/fold_bl_run_floors.sh),
  [`pipeline/organoid_disease/inference/organoid_baselines_designA.py`](../pipeline/organoid_disease/inference/organoid_baselines_designA.py),
  [`pipeline/organoid_disease/modules/organoid_make_testzarr.py`](../pipeline/organoid_disease/modules/organoid_make_testzarr.py)
- **Resources:** 4 CPUs, 13 to 16 GB peak memory, 16 to 27 min per study when the evaluation zarrs are built in the same job.

## Step 3. Train STATE from random initialization, per fold and seed

The launcher first builds the training data of the fold (once per fold): for every training study, the unique cells of each
training day (at most 2,000 per day) from the trajectory zarr, and every ordered pair of days (i, j > i), with the source
cells labelled `control` and the target cells labelled `to_orgday_<day>`. The perturbation feature is the 1-dimensional
developmental coordinate u of the target day; batch = human; no embryo rows. It then runs `state tx train` for 48,000 steps
(seeds 42, 1, 2; batch size 16, cell set 512, gene output space, batch encoder on; checkpoint every 4,800 steps) and calls
step 5 with the checkpoints at 24,000 and 48,000 steps. The paper uses 24,000 steps; the checkpoint rule reads both.

```bash
HELD=fold1 SEED=42 bash pipeline/organoid_disease/training/run_state_loo.sh     # HELD = fold1 to fold5; SEED = 42, 1, 2
bash pipeline/organoid_disease/training/launch_f5_scratch.sh                    # all 15 STATE runs and the 15 CellFlow runs of step 4
```

- **Inputs:** trajectory zarrs of step 3 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md);
  `$DEVO_PAPER_WORK/baselines/state_data/state_expr_nc_tgt/data/{pert_features.pt, dev.h5ad}` of the embryo STATE build
  (variable `STATE_SHIP_DATA`); Copy files of step 2
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/fold/state/state_data_scratch_fold<k>/data/{dev.h5ad, pert_features.pt, config.toml}`
  (966,351 to 1,124,337 rows, about 15 GB);
  `.../fold/state/state_loo_scratch_fold<k>_s<seed>/run/checkpoints/step00{24000,48000}.ckpt`;
  predictions `pred_f5stscratch{24000,48000}_s<seed>_{1s,ro}_*.npy`
- **Scripts:** [`pipeline/organoid_disease/training/run_state_loo.sh`](../pipeline/organoid_disease/training/run_state_loo.sh),
  [`pipeline/organoid_disease/training/launch_f5_scratch.sh`](../pipeline/organoid_disease/training/launch_f5_scratch.sh),
  [`pipeline/organoid_disease/data_prep/make_state_loo.py`](../pipeline/organoid_disease/data_prep/make_state_loo.py);
  from the comparison-methods scripts of the embryo section:
  [`baseline_data.py`](../pipeline/baselines/lib/baseline_data.py), [`baseline_cond.py`](../pipeline/baselines/lib/baseline_cond.py),
  [`prebuild_obsm_mmap.py`](../pipeline/baselines/data_prep/prebuild_obsm_mmap.py),
  [`paths.sh`](../pipeline/baselines/lib/paths.sh)
- **Resources:** 1 GPU, 10 CPUs, 28 to 32 GB peak memory, 1 h 05 min to 1 h 49 min per run.

## Step 4. Train CellFlow from random initialization, per fold and seed

The launcher runs the CellFlow training script of the embryo benchmark with `CF_LOO_HELD=fold<k>` and `CF_LOO_EMBRYO=0`. The
units are the training studies of the fold (unique cells, at most 2,000 per day, every ordered pair of days), with the
species covariate human and the target u as the condition. The step share of a study is proportional to its number of days.
Training runs for 180,000 iterations (seeds 0, 1, 2). The model is saved at 90,000 and 180,000 iterations, and step 5 runs
for both. The paper uses 90,000 iterations. CellFlow has no resume: an interrupted job starts again.

```bash
HELD=fold1 SEED=0 bash pipeline/organoid_disease/training/run_cf_loo.sh         # HELD = fold1 to fold5; SEED = 0, 1, 2
```

The launcher sets `CF_RANDOM_PAIRS=1 BASE_SHARED_U=1 BASE_SRC_COND=0 CF_TUTORIAL_ARCH=0 CF_SPACE=gene CF_BALANCED=0
CF_LOO_EMBRYO=0 CF_SWEEP_EVERY=90000 CF_SWEEP_ONLY=90000,180000 CF_SKIP_FINAL=1` and passes the arguments `180000 90000`.

- **Inputs:** trajectory zarrs of step 3 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md);
  Copy files of step 2
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/fold/cellflow/cf_loo_scratch_fold<k>_s<seed>/checkpoint/sweep/cf_loo_scratch_fold<k>_s<seed>_it{90000,180000}_CellFlow.pkl`
  (about 25 GB each); predictions `pred_f5cfscratch{90000,180000}_s<seed>_{1s,ro}_*.npy`
- **Scripts:** [`pipeline/organoid_disease/training/run_cf_loo.sh`](../pipeline/organoid_disease/training/run_cf_loo.sh);
  from the comparison-methods scripts of the embryo section:
  [`cellflow_xspecies.py`](../pipeline/baselines/training/cellflow_xspecies.py) (training script),
  [`baseline_data.py`](../pipeline/baselines/lib/baseline_data.py), [`baseline_cond.py`](../pipeline/baselines/lib/baseline_cond.py),
  [`cf_balanced_sampler.py`](../pipeline/baselines/lib/cf_balanced_sampler.py)
- **Resources:** 1 GPU, 8 CPUs, 34 to 45 GB peak memory, 36 to 60 min per run.

## Step 5. Predict the held-out studies with STATE and CellFlow

One-step: the source cells of each transition are the Copy file of step 2, so every method receives the same cells. The
model predicts the target day, conditioned on the u of `organoid culture day <target>` (human). Rollout: the model starts
from the rollout Copy file (first day) and receives each prediction as the source of the next day. STATE predicts through
`state_aligned_infer.predict` (one predicted cell per given cell; the given cells are the control set). CellFlow solves the
ODE with `max_steps` 4096 and `throw=True`, so an unfinished solve stops the run. Each prediction has a `.prov.json` file
with the checkpoint path. The scripts assert that the number of written files equals the number of expected transitions.
The launchers of steps 3, 4 and 6 call this step.

```bash
LOO_MODE=onestep METHOD=cf TAG=f5cfscratch90000_s0 CKPT=<pkl file> STUDIES="brain_pau brain_sam int_cap panc_li" \
  bash pipeline/organoid_disease/inference/run_bl_loo_infer.sh
LOO_MODE=rollout METHOD=state TAG=f5stscratch24000_s42 MD=<run folder> CKPT=<ckpt file> PF=<pert_features.pt> STUDIES="..." \
  bash pipeline/organoid_disease/inference/run_bl_loo_infer.sh
```

- **Inputs:** Copy files of step 2; a checkpoint; for STATE the run folder and the `pert_features.pt` of the training build
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_<tag>_1s_<study>_d<a>_d<b>_unknown.npy`,
  `pred_<tag>_ro_<study>_d<t>_unknown.npy`, each with `.prov.json`
- **Scripts:** [`pipeline/organoid_disease/inference/run_bl_loo_infer.sh`](../pipeline/organoid_disease/inference/run_bl_loo_infer.sh),
  [`pipeline/organoid_disease/inference/state_loo_infer.py`](../pipeline/organoid_disease/inference/state_loo_infer.py),
  [`pipeline/organoid_disease/inference/cellflow_loo_infer.py`](../pipeline/organoid_disease/inference/cellflow_loo_infer.py);
  [`state_aligned_infer.py`](../pipeline/baselines/inference/state_aligned_infer.py) of the embryo section
- **Resources:** 1 GPU, 8 CPUs, 11 GB peak memory; 3 to 6 min for 20 studies and both modes.

## Step 6. Apply the embryo STATE and CellFlow models without organoid training

The launcher applies the models of the embryo benchmark (Figure 2) to all 20 held-out studies with step 5: STATE
`state_expr_nc_tgt_bal` (seeds 42, 1, 2; `final.ckpt`; perturbation features of the build `state_expr_nc_tgt`) and CellFlow
`cellflow_gene_abl_aln_u_s{0,1,2}` at 180,000 iterations. The prediction tags are `f5stzs_s<seed>` and `f5cfzs_s<seed>`.

```bash
bash pipeline/organoid_disease/inference/launch_f5_zs_bl.sh
```

- **Inputs:** under `$DEVO_PAPER_WORK/baselines/checkpoints` (variable `BL_MODELS`):
  `state_expr_nc_tgt_bal{,_s1,_s2}/run/checkpoints/final.ckpt` and
  `cellflow_gene_abl_aln_u_s{0,1,2}/checkpoint/sweep/cf_gene_abl_aln_u_s<seed>_it180000_CellFlow.pkl`;
  `$DEVO_PAPER_WORK/baselines/state_data/state_expr_nc_tgt/data/pert_features.pt` (variable `STATE_DATA_ROOT`); Copy files of step 2
- **Outputs:** `pred_f5{stzs,cfzs}_s<seed>_{1s,ro}_*.npy` in the fold prediction folder
- **Scripts:** [`pipeline/organoid_disease/inference/launch_f5_zs_bl.sh`](../pipeline/organoid_disease/inference/launch_f5_zs_bl.sh),
  with the scripts of step 5
- **Resources:** 1 GPU, 8 CPUs, 7 to 11 GB peak memory; 3 min (STATE) and 6 min (CellFlow) per model for 20 studies and both modes.

## Notes

- STATE and CellFlow need their own environments and the local patches that [data and software](3_00_data_and_software.md)
  lists. Set `STATE_BIN` and `CELLFLOW_PY` before steps 3 to 6.
- The embryo STATE and CellFlow models of step 6 are trained by the comparison-methods scripts of the embryo section
  (`pipeline/baselines/`).
<!-- nav -->
[Contents](README.md) | Previous: [Organoid benchmark: Devo models and their predictions](3_02_organoid_benchmark_devo.md) | Next: [Organoid benchmark: scores, accuracy panels and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md)
