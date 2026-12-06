<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md) | Next: [Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md)
# Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow

**Results section:** Devo predicts how genetic knockouts alter zebrafish development  
**Paragraph of the main text:** "We used the zebrafish perturbation atlas ZSCAPE ..."; "We first held out 15 knockout × stage combinations ..."  
**Figures:** none on this page (the predictions are scored and drawn in the next four pages: 4E to 4I, S11B to S11I, S12)

Devo, STATE and CellFlow are trained from random initialization on the same training conditions, once per held-out set, and
each knockout is encoded by the same gene vectors. The inputs are the atlas, the held-out sets, the test table, the stage
table and the knockout tokens of [Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md)
(steps 2, 4 and 5). Steps 1 and 2 build the training pairs of Devo and train it. Steps 3 to 5 train the two comparison
methods. Step 6 writes the reference predictions (copies, added mean effects and the replicate embryos). Steps 7 to 9 generate
the cells of every test with the three models, from the same 2,500 source cells. The outputs are the files in
`W/predictions_v3/` and one manifest per test and method; all scores of the next pages are computed from them. All training
and model inference steps need one GPU.

## Step 1. Build the training pairs of Devo

For one held-out set, the script writes rows with two frames (source cell, target cell). Only training conditions are
used. There are four kinds of pairs of conditions: control to control at a later stage; plate-matched control to knockout at
the same stage; knockout to the same knockout at a later stage; and control to knockout at a later stage. Cells are paired
at random, with 3,000 rows per pair of conditions (seed 20261119). No optimal transport is computed. Each row carries the
stage of both frames and the knockout of both frames (`none` for control cells).

```bash
for H in H1 H2 H2strict H3 H4; do python pipeline/zebrafish/data_prep/build_devo_zarr.py $H; done
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad`, `W/splits/v3/<H>.json`
- **Outputs:** `W/data/devo_zarr/zscape_<H>_train.zarr`, `zscape_<H>_train_summary.csv` (the list of pairs; H4: 729,000 rows)
- **Scripts:** [`pipeline/zebrafish/data_prep/build_devo_zarr.py`](../pipeline/zebrafish/data_prep/build_devo_zarr.py)
- **Resources:** 4 CPU, 24 GB, 10 min per held-out set

## Step 2. Train Devo

The launcher calls `train_otv4_ar_zscape.py`, which is the training entry point of the embryo model with one added data
variant (`--data zscape`). The model is the flow-matching model of the embryo part, conditioned on the scalar stage u and on
the knockout token.

- Arguments: `--data zscape --flow_matching true --source_cond_mode isolated --residual_target false --delta_u_cond true --lr 1e-4 --lambda_contrastive 0.0 --random_frame_pairs true --llama false --lambda_moment 1.0 --steps 30000 --save_interval 3000 --seed <seed>`; batch size 512.
- Environment set by the launcher: `DEVO_NO_TEXT_EMBED=1`, `DEVO_TRAIN_SPLIT_ONLY=1`, `DEVO_HELDOUT_CT=1`, `DEVO_EXCLUDE_STAGES="embryonic day 8.55"`, `DEVO_P_STAGE_TEXT_DROP=0.3`, `DEVO_P_STAGE_U_DROP=0.3` (without effect when the text embedding is off), and the tables of step 5 of the previous page. Latent arms add `DEVO_LATENT=ae`, `DEVO_LATENT_K=200`, `DEVO_LATENT_REC=5.0` and the latent basis of the embryo model.
- Arms (`ARM`): `lat_sc` and `gene_sc` train from random initialization on the store of step 1 only. `lat_ft` and `gene_ft` start from the checkpoint of the embryo model (the step counter and the learning-rate schedule start again) and mix 0.80 knockout data with 0.20 embryo data.
- Runs of the paper (38): `lat_sc` and `lat_ft` for H1, H2, H2strict, H3 and H4 with seeds 42, 1 and 2; `gene_sc` and `gene_ft` for H1, H2, H2strict and H3 with seed 42. The figures show `lat_sc`; Figure S11I compares it with `lat_ft`.

The weights of step 30,000 are used, not the moving average.

```bash
ARM=lat_sc H=H4 SEED=42 bash pipeline/zebrafish/training/run_devo_train.sh
```

- **Inputs:** `W/data/devo_zarr/zscape_<H>_train.zarr` (step 1), `W/data/tables/`; latent arms: `basis_embryo_train.npz`; `lat_ft` and `gene_ft`: the checkpoint and the three training stores of the embryo model
- **Outputs:** `W/runs/output_zs_<ARM>_<H>_s<SEED>/model_step030000.pt`, `env.txt` (the environment of the run), `progress.csv`, `log.txt`
- **Scripts:** [`pipeline/zebrafish/training/run_devo_train.sh`](../pipeline/zebrafish/training/run_devo_train.sh), [`pipeline/zebrafish/training/train_otv4_ar_zscape.py`](../pipeline/zebrafish/training/train_otv4_ar_zscape.py)
- **Resources:** 1 GPU, 8 CPU, 48 GB requested; 19 min (`lat_sc`, `gene_sc`), 39 min (`lat_ft`)

## Step 3. Build the training data of STATE

For one training, the script writes the expression file, the perturbation features and the configuration file. The feature
of a label is the knockout token (zeros for control) followed by u of the target; for the sources S2 and S3 it also holds u
of the source and the difference. The layout follows the source: in the S1 trainings the control cells of the same stage
are the basal cells and the batch is the hash plate; in H1S2 and H4S2 the basal cells are the control cells at 18 hpf; in
H3S3 and H4S3 the basal cells are the cells of the same condition at the earlier stage. Cells are capped at 8,000 per label
and context (seed 0).

```bash
for T in H1S1 H2S1 H2strictS1 H1S2 H3S3 H4S3 H4S2; do python pipeline/zebrafish/data_prep/make_state_zscape.py $T; done
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad`, `W/splits/v3/<H>.json`, `W/splits/v3/tests.csv`, `W/data/tables/stage_U_label_v2_alltime_zscape.tsv`, `W/data/tables/ko_tokens_2560.npz`
- **Outputs:** `W/state/<training>/data/{dev.h5ad, pert_features.pt, config.toml}`, `W/state/<training>/labels_infer.csv` (every test label with its basal context), `W/state/<training>/strategy.txt`
- **Scripts:** [`pipeline/zebrafish/data_prep/make_state_zscape.py`](../pipeline/zebrafish/data_prep/make_state_zscape.py)
- **Resources:** 8 CPU, 64 GB requested

## Step 4. Train STATE

The launcher calls `state tx train` with the arguments that the embryo benchmark uses for STATE and three changes. The mapping
of control cells is `batch` (plate-matched) for the S1 trainings and `random` otherwise. The batch encoder is off
(`model.kwargs.batch_encoder=false`), because the batch is the hash plate. A checkpoint is written every 4,000 steps. Each
run has 28,000 steps and batch size 16; the seeds are 42, 1 and 2 (7 trainings x 3 seeds = 21 runs). The launcher first
calls `prebuild_obsm_mmap.py` of the comparison-methods part to write a memory-mapped copy of the expression matrix.

```bash
TRN=H4S2 STSEED=42 bash pipeline/zebrafish/training/run_state_train.sh
```

- **Inputs:** `W/state/<training>/data/`, `W/state/<training>/strategy.txt` (step 3)
- **Outputs:** `W/state/<training>/run_s<seed>/run/checkpoints/final.ckpt`
- **Scripts:** [`pipeline/zebrafish/training/run_state_train.sh`](../pipeline/zebrafish/training/run_state_train.sh), [`pipeline/baselines/data_prep/prebuild_obsm_mmap.py`](../pipeline/baselines/data_prep/prebuild_obsm_mmap.py)
- **Resources:** 1 GPU, 8 CPU, 40 GB requested (16 to 30 GB used), 33 to 47 min

## Step 5. Train CellFlow

CellFlow is trained in gene space with the architecture of its zebrafish tutorial and the gene vectors of `zesta.h5ad` as
tokens of the two target genes. The time covariate is u, not the logarithm of hpf. The source layouts are those of step 3.
Each run has 80,000 iterations in chunks of 20,000 (`TOTAL`, `CHUNK`) with batch size 2,048. The model seeds are 0 (run name
without suffix), 1 and 2 (`CF_SEED`; 21 runs). Cells are capped at 8,000 per condition (seed 0). After each chunk the script
logs a convergence probe: the energy distance in the control PCA on 6 training conditions.

```bash
MODE=train TRN=H4S2 CF_SEED=0 bash pipeline/zebrafish/training/run_cf.sh
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad`, `W/splits/v3/`, `W/data/tables/stage_U_label_v2_alltime_zscape.tsv`, `W/embedding/ctrl_pca_portable.npz`, `$DEVO_PAPER_DATA/zscape/zesta.h5ad`
- **Outputs:** `W/cellflow/<training>[_s<seed>]/rolling/` (model), `rolling_state.json`, `val_curve.csv`
- **Scripts:** [`pipeline/zebrafish/training/run_cf.sh`](../pipeline/zebrafish/training/run_cf.sh), [`pipeline/zebrafish/training/cf_zscape.py`](../pipeline/zebrafish/training/cf_zscape.py), [`pipeline/zebrafish/training/stoprule.py`](../pipeline/zebrafish/training/stoprule.py)
- **Resources:** 1 GPU, 8 CPU, 96 GB requested, 41 min

## Step 6. Write the reference predictions

For one test, the script writes the references that the figures show next to the models. Each reference has 2,500 cells and
3 draws (seeds 1000, 1001 and 1002). Knockout effects are taken against plate-matched control cells of the same stage, and
averages use training conditions only.

| Name in the tables | Name in the figures | Construction |
|---|---|---|
| `identity` | Source Ctrl (Copy Stage in test `4_H3xS3`) | the source cells unchanged |
| `nearest_stage` | Copy Stage | measured cells of the same knockout at its nearest training stage (in log hpf) |
| `ctrl_tgtstage` | Target Ctrl | plate-matched control cells of the target stage |
| `last_effect` | Copy Effect | control cells of the target stage plus the effect of the knockout at its last training stage (H4 tests) |
| `mean_other_ko` | Perturb Mean | control cells of the target stage plus the mean effect of the training knockouts at that stage |
| `mean_same_ko`, `neighbour_mean` | not shown | further references of the S1 and S3 tests |
| `ceiling` | replicate embryos | embryo half A of the measured target, scored against half B |

```bash
for t in 1_H1xS1 2_H1xS2 3_H2xS1 3_H2strictxS1 4_H3xS3 5_H3xS2 6_H4xS3 7_H4xS2; do
  python pipeline/zebrafish/inference/gen_baselines_v3.py $t
done
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad`, `W/splits/v3/tests.csv`, `W/splits/v3/<H>.json`
- **Outputs:** `W/predictions_v3/pred_z3_<test>_<source>_<reference>_d<draw>_<target>_unknown.npy`, `W/baselines/manifests_v3/<test>.txt`
- **Scripts:** [`pipeline/zebrafish/inference/gen_baselines_v3.py`](../pipeline/zebrafish/inference/gen_baselines_v3.py)
- **Resources:** 2 CPU, 16 GB, 1 min per test

## Step 7. Generate cells with Devo

For every test of the held-out set, the model generates 2,500 cells from 2,500 source cells. The source cells are those of
draw 0 of the `identity` reference (seed 1000), so that model and reference are paired. The prediction is made in one step
from the source stage to the target stage. When the two stages differ, a rollout through the measured intermediate stages
(18, 24, 36, 48, 72 hpf) is also written, with the suffix `_roll`. The sampler uses 100 steps (`DEVO_FM_STEPS=100`), and the
torch and numpy seeds are fixed for each call. Conditioning is u and the knockout token of source and target.

```bash
ARM=lat_sc H=H4 SEED=42 bash pipeline/zebrafish/inference/run_devo_infer.sh     # one of the 38 runs of step 2
```

- **Inputs:** `W/runs/output_zs_<ARM>_<H>_s<SEED>/model_step030000.pt` (step 2), `W/data/zscape_1925_lognorm.h5ad`, `W/splits/v3/tests.csv`, `W/data/tables/`
- **Outputs:** `W/predictions_v3/pred_zm_<test>_<source>_<arm>[_s<seed>][_roll]_<target>_unknown.npy`, `W/models/manifests/<test>__<arm>[_s<seed>].txt`
- **Scripts:** [`pipeline/zebrafish/inference/run_devo_infer.sh`](../pipeline/zebrafish/inference/run_devo_infer.sh), [`pipeline/zebrafish/inference/infer_devo_v3.py`](../pipeline/zebrafish/inference/infer_devo_v3.py), [`pipeline/zebrafish/inference/devo_infer_common.py`](../pipeline/zebrafish/inference/devo_infer_common.py)
- **Resources:** 1 GPU, 8 CPU, 48 GB requested, 4.5 min

## Step 8. Generate cells with STATE

The script calls `predict_step` of the trained model on the same source cells as step 7, with the perturbation feature of
the held-out label. It stops with an error if every prediction equals its input.

```bash
TRN=H4S2 STSEED=42 bash pipeline/zebrafish/inference/run_state_infer.sh     # 21 runs
```

- **Inputs:** `W/state/<training>/run_s<seed>/run/checkpoints/final.ckpt` (step 4), `W/state/<training>/data/pert_features.pt`, `labels_infer.csv` (step 3)
- **Outputs:** `W/predictions_v3/pred_zm_<test>_<source>_state[_s<seed>]_<target>_unknown.npy`, `W/models/manifests/<test>__state[_s<seed>].txt`
- **Scripts:** [`pipeline/zebrafish/inference/run_state_infer.sh`](../pipeline/zebrafish/inference/run_state_infer.sh), [`pipeline/zebrafish/inference/infer_state_v3.py`](../pipeline/zebrafish/inference/infer_state_v3.py)
- **Resources:** 1 GPU, 8 CPU, 48 GB requested, 3 min

## Step 9. Generate cells with CellFlow

The launcher of step 5 is called with `MODE=predict`. CellFlow integrates with `max_steps=4096, throw=True` on the same
source cells as step 7.

```bash
MODE=predict TRN=H4S2 CF_SEED=0 bash pipeline/zebrafish/training/run_cf.sh     # 21 runs
```

- **Inputs:** `W/cellflow/<training>[_s<seed>]/rolling/` (step 5)
- **Outputs:** `W/predictions_v3/pred_zm_<test>_<source>_cellflow[_s<seed>]_<target>_unknown.npy`, `W/models/manifests/<test>__cellflow[_s<seed>].txt`
- **Scripts:** [`pipeline/zebrafish/training/run_cf.sh`](../pipeline/zebrafish/training/run_cf.sh), [`pipeline/zebrafish/training/cf_zscape.py`](../pipeline/zebrafish/training/cf_zscape.py)
- **Resources:** 1 GPU, 8 CPU, 96 GB requested, 1 min

## Notes

- Training lengths of the comparison methods. The lengths were chosen once, on the first training of each method (H1S1,
  first seed), with the early-stop rule of `stoprule.py` on the convergence probe: 28,000 steps for STATE and 80,000
  iterations for CellFlow. Every run trains to these fixed lengths. The early-stop option of `cf_zscape.py`
  (`CF_EARLY_STOP=1`) is off by default.
- The STATE and CellFlow environments, their patch files and the variables `STATE_BIN` and `PY_CELLFLOW` are described in
  [Zebrafish knockout atlas: data and software](4b_00_data_and_software.md).
- `train_otv4_ar_zscape.py` keeps the data variants of other experiments of the embryo entry point, so that the code that
  runs for `--data zscape` is the code of the embryo model. This part uses `--data zscape` only.
- The generated cells are not stored in this repository. The score tables that are computed from them are in
  `source_data/zebrafish/`.
<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md) | Next: [Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md)
