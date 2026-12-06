#!/bin/bash
# Training of one Devo model on healthy organoid data ("stage A"), through the arm launcher train_organoid_arm.sh.
# Called by run_fold_train.sh (step 2 of methods/3_02_organoid_benchmark_devo.md) and by the launchers of the disease models.
#
#   ARM=symdrop SEED=42 SCRATCH=1 A_TAG=<tag> STAGE_A_DATA=<data option> STEPS_A=40000 SAVE_INT_A=8000 LR=1e-4 bash run_ft_chain.sh
#
# The arm launcher (train_organoid_arm.sh) holds the settings of the arm, so the training
# flags of the arm (for symdrop: stage text dropout 0.3 and stage u dropout 0.3) are applied here exactly as in the embryo training.
#   SCRATCH=1   random initialization; run name v2u_hoct_<ARM>_s<SEED>_orgS_<A_TAG>
#   otherwise   warm start from PRE_CKPT (default: the embryo checkpoint of the same arm and seed at step 30,000);
#               run name v2u_hoct_<ARM>_s<SEED>_orgA_<A_TAG>; FT_SEED_STEP_A=0 restarts the step counter and the LR schedule
# A restarted job resumes from the last checkpoint of its own run folder; a run that reached its last step exits at once.
# Output: <checkpoint root of the arm launcher>/<run name>/model_step<N>.pt ; this pipeline uses
#         CKPT_ROOT=$DEVO_PAPER_WORK/organoid_disease/checkpoints
# resources used: 1 GPU (80 GB), 8 CPUs, 128 GB requested (16 GB peak measured for the fold models)
#SBATCH --job-name=org_ft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
ARM=${ARM:?set ARM}; SEED=${SEED:-42}
: "${STAGE_A_DATA:?set STAGE_A_DATA to a data option of train_otv4_ar_organoid.py}"
ARM_LAUNCHER=$DEVO_PAPER_REPO/pipeline/organoid_disease/training/train_organoid_arm.sh
export CKPT_ROOT=${CKPT_ROOT:-$DEVO_PAPER_WORK/organoid_disease/checkpoints}
PRE=${PRE_CKPT:-$DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_${ARM}_s${SEED}/model_step030000.pt}
if [ "${SCRATCH:-0}" != "1" ]; then
  [ -f "$PRE" ] || { echo "NO_PRETRAIN $PRE"; exit 1; }
fi
A_NAME=v2u_hoct_${ARM}_s${SEED}_orgA${A_TAG:+_$A_TAG}
[ "${SCRATCH:-0}" = "1" ] && A_NAME=v2u_hoct_${ARM}_s${SEED}_orgS${A_TAG:+_$A_TAG}

# Pad each batch to its own trajectory length (the data sets of one mix have different numbers of days).
export DEVO_DYNAMIC_MAXLEN=1
# Batch size 128: the long organoid chains do not fit an 80 GB GPU at the embryo batch size of 512.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BS_A=${BS_A:-128}
# The training script resolves the organoid data options through modules/organoid_common.py; the within-study OT builds are
# read from DEVO_KSWEEP_DIR (default: the folder of step 3 of methods/3_01_organoid_atlases_and_trajectories.md).
export PYTHONPATH=$DEVO_PAPER_REPO/pipeline/organoid_disease/modules:$PYTHONPATH
echo "=== organoid training arm=$ARM seed=$SEED  run=$A_NAME  data=$STAGE_A_DATA ($(date)) ==="
nvidia-smi --query-gpu=name,memory.free --format=csv || true

# HOLDOUT_CT=1 as in the embryo models of the v2u_hoct_* family. It has no effect on human organoid data (the three held-out cell
# types are mouse cell types); it matters when the mix contains the mouse embryo data.
if [ "${SCRATCH:-0}" = "1" ]; then
  echo "=== random initialization: $STAGE_A_DATA, 0 -> ${STEPS_A:-40000} ($(date)) ==="
  env -u FT_BASE ARM="$ARM" SEED="$SEED" NAME="$A_NAME" \
      DATA="$STAGE_A_DATA" LR="${LR:-1e-4}" STEPS="${STEPS_A:-40000}" \
      SAVE_INT="${SAVE_INT_A:-5000}" BS="$BS_A" \
      HOLDOUT_CT=1 ZINB=0 \
      bash "$ARM_LAUNCHER"
else
  echo "=== warm start from $PRE: $STAGE_A_DATA -> ${STEPS_A:-40000} ($(date)) ==="
  env -u FT_BASE ARM="$ARM" SEED="$SEED" NAME="$A_NAME" \
      FT_BASE="$PRE" FT_SEED_STEP=${FT_SEED_STEP_A:-30000} \
      DATA="$STAGE_A_DATA" LR="${LR_A:-1e-5}" STEPS="${STEPS_A:-40000}" \
      SAVE_INT="${SAVE_INT_A:-1500}" BS="$BS_A" \
      HOLDOUT_CT=1 ZINB=0 \
      bash "$ARM_LAUNCHER"
fi
A_CKPT=$CKPT_ROOT/${A_NAME}/model_step$(printf '%06d' "${STEPS_A:-40000}").pt
[ -f "$A_CKPT" ] || { echo "TRAINING_PRODUCED_NO_CKPT $A_CKPT"; exit 1; }
echo "=== done $A_NAME ($(date)) ==="
