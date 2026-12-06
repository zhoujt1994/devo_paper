<!-- nav -->
[Contents](README.md) | Previous: [Organoid atlases: preprocessing and trajectories within a study](3_01_organoid_atlases_and_trajectories.md) | Next: [Organoid benchmark: Copy, Linear, STATE and CellFlow](3_03_organoid_benchmark_comparison_methods.md)
# Organoid benchmark: Devo models and their predictions

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "To evaluate prediction in organoids, we used two published integrated atlases of human organoids ..."  
**Figures:** 3A, 3B, S9B, S9C (predictions; the panels are drawn in [scores and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md))

The benchmark is a cross-validation over studies. Twenty studies are split into five folds. A model is trained on the
studies of four folds and on 4 studies that are never held out, and it predicts every culture day of the studies of the
fifth fold. This page trains the Devo models and writes their predictions. The inputs are the trajectory zarrs of step 3 of
[organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md). Steps 1 and 2 train one model per fold and
seed from random initialization, on organoid data only. Step 3 predicts the held-out studies in two modes: one-step (from the
real cells of the preceding measured day) and rollout (from the real cells of the first measured day, then from the output
of the model). Step 4 applies the embryo model of Figure 2 to the same studies without organoid training (Figure S9C). The
predictions are scored in [scores and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md).

## Step 1. Compute the initial latent basis of each fold

The fold models work in a learned latent space. Its first linear layers are initialized with a PCA of training cells. For one
fold, the script reads the trajectory zarrs of the training studies only (the held-out fold is never read). Per study and day
it draws up to 600 trajectory rows and keeps each source cell once (seed 0). It stores the mean and the standard deviation
per gene and a 200-component PCA of the z-scored cells.

```bash
for K in 1 2 3 4 5; do python pipeline/organoid_disease/data_prep/build_basis_fold.py $K; done
```

- **Inputs:** trajectory zarrs of step 3 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md)
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/fold/bases/basis_fold<k>.npz` (mean, sd, loadings [genes, 200], singular values)
- **Scripts:** [`pipeline/organoid_disease/data_prep/build_basis_fold.py`](../pipeline/organoid_disease/data_prep/build_basis_fold.py)
- **Resources:** 4 CPUs, 5.5 GB, 47 s per fold.

## Step 2. Train one Devo model per fold and seed

Each model is trained on the 20 studies that are not in the fold (16 studies of the other folds and the 4 train-only
studies), without embryo data and without an embryo checkpoint (15 runs: 5 folds, seeds 42, 1, 2). The weight of a study is
its number of training days divided by the total. Settings: arm `symdrop` (stage text dropout 0.3, stage u dropout 0.3), flow
matching, source conditioning `isolated`, delta-u conditioning, moment loss weight 1.0, random frame pairs, learning rate
1e-4, batch size 128, 40,000 steps, one checkpoint every 8,000 steps. Latent model: `DEVO_LATENT=ae`, `DEVO_LATENT_K=100`,
`DEVO_LATENT_REC=1.0`, basis of step 1. The paper uses the checkpoint at step 32,000 (the rule is step 3 of
[scores and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md)). A restarted job resumes from its last
checkpoint.

```bash
FOLD=1 SEED=42 bash pipeline/organoid_disease/training/run_fold_train.sh      # FOLD = 1 to 5, SEED = 42, 1, 2
```

The launcher calls the training script with `--data organoid_fold<k> --flow_matching true --source_cond_mode isolated
--residual_target false --delta_u_cond true --lr 1e-4 --lambda_contrastive 0.0 --random_frame_pairs true --llama false
--lambda_moment 1.0 --steps 40000 --save_interval 8000 --seed <seed> --batch_size 128 --lambda_zinb 0` and the environment
`DEVO_DYNAMIC_MAXLEN=1 DEVO_TRAIN_SPLIT_ONLY=1 DEVO_P_STAGE_TEXT_DROP=0.3 DEVO_P_STAGE_U_DROP=0.3 DEVO_HELDOUT_CT=1
DEVO_ORG_COUPLING_SPACE=hvg`.

- **Inputs:** trajectory zarrs of step 3 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md);
  basis of step 1; stage tables of the embryo section (`GPT_embeddings_stage_alltime.tsv`, `stage_U_label_v2_alltime.tsv`)
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_symdrop_s<seed>_orgS_dA_f5la_loo_fold<k>/model_step0{08,16,24,32,40}000.pt`
- **Scripts:** [`pipeline/organoid_disease/training/run_fold_train.sh`](../pipeline/organoid_disease/training/run_fold_train.sh),
  [`run_ft_chain.sh`](../pipeline/organoid_disease/training/run_ft_chain.sh) (training of one model on organoid data),
  [`train_organoid_arm.sh`](../pipeline/organoid_disease/training/train_organoid_arm.sh) (arm launcher),
  [`train_otv4_ar_organoid.py`](../pipeline/organoid_disease/training/train_otv4_ar_organoid.py) (training script; the same
  script as [`pipeline/embryo/training/train_otv4_ar.py`](../pipeline/embryo/training/train_otv4_ar.py) with the data options
  of this section)
- **Resources:** 1 GPU (80 GB card), 8 CPUs, 16 to 21 GB peak memory; 16,000 steps in 13 min; 153,827,605 parameters.

## Step 3. Predict the held-out studies, one-step and rollout

One call handles one fold model and all held-out studies of its fold. One-step: for every pair of consecutive days, the
model generates the cells of the later day from up to 2,500 real cells of the earlier day. All cells of the study are
eligible (`DEVO_ORG_EVAL_ALLCELLS=1`), because the study was never trained on. Rollout: frame 0 holds up to 2,500 real cells
of the first day, and every later day is generated from the output of the model for the preceding day
(`devo.sample_utils.sample_sequence`). The sampler is seeded (`DEVO_SAMPLE_SEED`, default 0). The evaluation zarrs are built
on demand. Run the launcher for the checkpoints 024000, 032000 and 040000, because the checkpoint rule compares the three.

```bash
FOLD=1 SEED=42 STEP=032000 bash pipeline/organoid_disease/inference/run_fold_eval.sh   # FOLD 1 to 5; SEED 42, 1, 2; STEP 024000, 032000, 040000
```

Environment that the launchers set: `DEVO_LATENT=ae DEVO_LATENT_K=100 DEVO_LATENT_REC=1.0 DEVO_LATENT_BASIS=<basis of the
fold> DEVO_NO_CLIP_GEN=1 DEVO_ORG_REAL_BASIS=all DEVO_SRC_MIN_CELLS=30 DEVO_ORG_EVAL_ALLCELLS=1`.

- **Inputs:** checkpoints of step 2; basis of step 1; atlas files of step 1 of
  [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md); `stage_U_label_v2.tsv` of the embryo section
- **Outputs:** in `$DEVO_PAPER_WORK/organoid_disease/fold/preds/`:
  `pred_dA_f5la_<study>_s<seed>[_s<step>]_1s_<study>_d<a>_d<b>_unknown.npy` (one-step) and
  `pred_dA_f5la_<study>_s<seed>[_s<step>]_ro_<study>_d<t>_unknown.npy` (rollout, one file per generated day; the chain files
  are in `chain/`). The step is omitted from the name for 040000.
- **Scripts:** [`pipeline/organoid_disease/inference/run_fold_eval.sh`](../pipeline/organoid_disease/inference/run_fold_eval.sh),
  [`run_designA_1step.sh`](../pipeline/organoid_disease/inference/run_designA_1step.sh) and
  [`organoid_infer.py`](../pipeline/organoid_disease/inference/organoid_infer.py) (one-step),
  [`run_designA_eval.sh`](../pipeline/organoid_disease/inference/run_designA_eval.sh) and
  [`organoid_rollout.py`](../pipeline/organoid_disease/inference/organoid_rollout.py) (rollout),
  [`modules/organoid_make_testzarr.py`](../pipeline/organoid_disease/modules/organoid_make_testzarr.py) (evaluation zarrs);
  the sampler is the function `run_one_pair` of
  [`pipeline/embryo/inference/run_inference.py`](../pipeline/embryo/inference/run_inference.py)
- **Resources:** 1 GPU, 8 CPUs, 8 GB peak memory; 11 to 14 min per fold, seed and checkpoint.

## Step 4. Apply the embryo model to the organoid studies without organoid training

The latent embryo model of Figure 2 (run `v2u_hoct_symdrop_latae200r5_s<seed>`, step 30,000) predicts the same 20 studies,
one-step and rollout, with the scripts of step 3 in the mode `f5zs`. The stage text embedding is switched off
(`DEVO_NO_TEXT_EMBED=1`), as in Figure 2. Latent settings of this model: `DEVO_LATENT=ae`, `DEVO_LATENT_K=200`, the basis of
the embryo training data; `DEVO_LATENT_REC` is not set. The folds only split the work; the model is the same for all folds.

```bash
FOLD=1 SEED=42 bash pipeline/organoid_disease/inference/run_zs_eval.sh       # FOLD 1 to 5; SEED 42, 1, 2
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_latae200r5_s<seed>/model_step030000.pt` and
  `$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz` of the embryo section; atlas files
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_dA_f5zs_<study>_s<seed>_{1s,ro}_<study>_*.npy`
- **Scripts:** [`pipeline/organoid_disease/inference/run_zs_eval.sh`](../pipeline/organoid_disease/inference/run_zs_eval.sh),
  with the scripts of step 3
- **Resources:** 1 GPU, 8 CPUs, 7 GB peak memory, 14 min for fold 1.

## Notes

- Training and inference need a GPU.
- The main text also reports organoid models that start from the embryo model. Their training and inference are not part
  of this repository; their scores are rows of the score tables in `source_data/organoid_disease/fold_scores/` (see the
  Notes of [scores and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md)).
<!-- nav -->
[Contents](README.md) | Previous: [Organoid atlases: preprocessing and trajectories within a study](3_01_organoid_atlases_and_trajectories.md) | Next: [Organoid benchmark: Copy, Linear, STATE and CellFlow](3_03_organoid_benchmark_comparison_methods.md)
