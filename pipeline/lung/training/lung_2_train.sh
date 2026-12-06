#!/bin/bash
# Step 5 of methods/6_01_lung_dataset_pairs_training_prediction.md: train Devo spatial and Devo no spatial of the lung figures (run_latent_fix.sh).
# The probability that the target cell-type label is withheld rises from 0 to 1 over the schedule; at inference the label is
# always withheld. The paper uses the checkpoint at 10,000 steps, linked here as lung15_latent_dyn_{nbrmean,nosp}_c10k/model.pt.
# Usage : bash lung_2_train.sh [GPU_SPATIAL] [GPU_NOSPATIAL]
# Output: $DEVO_PAPER_WORK/lung/lung15_latent_dyn_{nbrmean,nosp}/ and lung15_latent_dyn_{nbrmean,nosp}_c10k/model.pt
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
W=$DEVO_PAPER_WORK/lung; G1=${1:-0}; G2=${2:-1}
DEVO_LU_TGT_CT_P_START=0 DEVO_LU_TGT_CT_P_END=1 bash $HERE/run_latent_fix.sh dyn spatial   0.5 1024 0.05 $G1 &
DEVO_LU_TGT_CT_P_START=0 DEVO_LU_TGT_CT_P_END=1 bash $HERE/run_latent_fix.sh dyn nospatial 0.5 1024 0.05 $G2 &
wait
for r in dyn_nbrmean dyn_nosp; do d=lung15_latent_${r}_c10k
  [ -s "$W/lung15_latent_$r/ckpt_010000.pt" ] || { echo "missing checkpoint at 10,000 steps of $r"; exit 1; }
  mkdir -p "$W/$d"; ln -sfn "$W/lung15_latent_$r/ckpt_010000.pt" "$W/$d/model.pt"
done
echo "lung training DONE"
