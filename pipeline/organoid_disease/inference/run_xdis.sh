#!/bin/bash
# Control tokens of the ASD analysis: train the token model with the human pairs of another token, then apply that token to
# mouse wild-type cells (step 5 of methods/3_08_asd_token_effect.md).
#   TAG=SCZ  DIS="Schizophrenia"          SEED=42 bash inference/run_xdis.sh
#   TAG=PTHS DIS="Pitt-hopkins syndrome"  SEED=42 bash inference/run_xdis.sh
#   TAG=SHAM DIS="Myotonic dystrophy"     SEED=42 bash inference/run_xdis.sh      (mock token; its label reuses the row of a disease without pairs)
# Seeds 42, 1, 2. Training = training/run_schwarz2_train.sh with VAR=xsp<TAG> (30,000 -> 50,000 steps, save every 10,000).
# Outputs $DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_xsp<TAG>_s<SEED>/model_step050000.pt
#         $DEVO_PAPER_WORK/organoid_disease/schwarz2026/preds2x/xsp<TAG>_s<SEED>.npz
# Resources used: 1 GPU, 8 CPUs, 12 GB (128 GB requested), 16 minutes (training 15 minutes).
#SBATCH --job-name=xdis
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1:30:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
TAG=${TAG:?set TAG}; DIS=${DIS:?set DIS}; SEED=${SEED:?set SEED}
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; H="$DEVO_PAPER_WORK/organoid_disease/schwarz2026"; PY=${DEVO_PY:-python}
VAR=xsp$TAG SEED=$SEED SAVE=10000 bash "$G/training/run_schwarz2_train.sh"
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
$PY -u "$G/inference/gen_xdis.py" --ckpt "$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_xsp${TAG}_s$SEED/model_step050000.pt" --tag xsp${TAG}_s$SEED --disease "$DIS"
[ -s "$H/preds2x/xsp${TAG}_s$SEED.npz" ] || { echo "NO OUTPUT"; exit 1; }
echo "XDIS_DONE $TAG $SEED"
