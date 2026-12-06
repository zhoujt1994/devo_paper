#!/bin/bash
# Step 2 of methods/3_02_organoid_benchmark_devo.md: Devo model of one fold of the organoid benchmark (Figure 3A, 3B, S9B, S9C).
#
#   FOLD=<1-5> SEED=<42|1|2> bash run_fold_train.sh          (15 runs: 5 folds x 3 seeds)
#
# The model is trained on organoid data only, from random initialization, in a learned latent space (autoencoder trained in the
# same run): arm symdrop (stage text dropout 0.3, stage u dropout 0.3), flow matching, learning rate 1e-4 with linear decay over
# 40,000 steps, batch size 128, 40,000 steps with a checkpoint every 8,000 steps. The paper uses the checkpoint at step 32,000.
# Data option organoid_fold<k> of the training driver: the within-study OT builds (step 3 of methods/3_01_organoid_atlases_and_trajectories.md, HVG coupling) of the 16 or 17 studies
# of the other four folds and of the 4 train-only studies; the weight of a study is proportional to its number of days.
# Latent settings: DEVO_LATENT=ae, DEVO_LATENT_K=100, DEVO_LATENT_REC=1.0, basis of the fold (step 1 of methods/3_02_organoid_benchmark_devo.md).
# Output: $DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_symdrop_s<SEED>_orgS_dA_f5la_loo_fold<k>/model_step{008000,...,040000}.pt
# resources used: 1 GPU (H100 80 GB), 8 CPUs, 128 GB requested, 16 to 21 GB peak memory; 16,000 steps in 13 min (about 35 min for 40,000 steps; the jobs were preempted and resumed)
#SBATCH --job-name=f5la
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
FOLD=${FOLD:?set FOLD (1-5)}; SEED=${SEED:-42}
[[ "$FOLD" =~ ^[1-5]$ ]] || { echo "FOLD must be 1-5, got $FOLD"; exit 1; }
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
export PYTHONPATH=$DEVO_PKG:$PYTHONPATH
export DEVO_LATENT=ae DEVO_LATENT_K=100 DEVO_LATENT_REC=1.0
export DEVO_LATENT_BASIS=$DEVO_PAPER_WORK/organoid_disease/fold/bases/basis_fold${FOLD}.npz
[ -s "$DEVO_LATENT_BASIS" ] || { echo "NO BASIS $DEVO_LATENT_BASIS (step 1 of methods/3_02_organoid_benchmark_devo.md)"; exit 1; }
export DEVO_ORG_COUPLING_SPACE=hvg
export DEVO_KSWEEP_DIR=$DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg
A_TAG="dA_f5la_loo_fold${FOLD}"
echo "=== organoid fold model  held-out fold=$FOLD  seed=$SEED  tag=$A_TAG ==="
env ARM=symdrop SEED="$SEED" SCRATCH=1 A_TAG="$A_TAG" STAGE_A_DATA="organoid_fold${FOLD}" STEPS_A=40000 SAVE_INT_A=8000 LR=1e-4 \
    DEVO_STOP_STEP=40000 bash "$HERE/training/run_ft_chain.sh"
D=$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_symdrop_s${SEED}_orgS_${A_TAG}
N=$(ls "$D"/model_step[0-9]*.pt 2>/dev/null | wc -l)
echo "  checkpoints written: $N"
[ -s "$D/model_step032000.pt" ] || { echo "NO CHECKPOINT AT STEP 32,000 -- $D"; exit 1; }
echo "FOLD_TRAIN_DONE fold=$FOLD seed=$SEED $(date)"
