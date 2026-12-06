#!/bin/bash
#SBATCH --job-name=zsti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --requeue
# Step 8 of methods/4b_02_zebrafish_training_and_predictions.md. STATE inference for one zebrafish training (inference/infer_state_v3.py).
# resources used: 1 GPU, 8 CPU, 48 GB, 3 min.
# Environment: TRN, STSEED (42, 1, 2; default 42), optional STATE_CKPT (default: final.ckpt of run_s<STSEED>),
#              STATE_BIN = folder with the python executable of the STATE environment (default: from PATH).
# The method name of seed 42 is `state`; seeds 1 and 2 are `state_s1` and `state_s2`.
# Inputs:  $DEVO_PAPER_WORK/zebrafish/state/<TRN>/run_s<STSEED>/run/checkpoints/final.ckpt (step 4 of methods/4b_02_zebrafish_training_and_predictions.md), state/<TRN>/ (step 3 of methods/4b_02_zebrafish_training_and_predictions.md)
# Outputs: $DEVO_PAPER_WORK/zebrafish/predictions_v3/, $DEVO_PAPER_WORK/zebrafish/models/manifests/
# Usage:   TRN=H4S2 STSEED=1 bash pipeline/zebrafish/inference/run_state_infer.sh
set -eo pipefail
: "${TRN:?set TRN}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
B=$DEVO_PAPER_WORK/zebrafish
[ -n "${STATE_BIN:-}" ] && export PATH=$STATE_BIN:$PATH
export STATE_USE_LATENT=1
S=${STSEED:-42}; SUF=""; [ "$S" != 42 ] && SUF=_s$S
CK=${STATE_CKPT:-$B/state/$TRN/run_s$S/run/checkpoints/final.ckpt}
[ -s "$CK" ] || { echo "FATAL: no checkpoint for $TRN"; exit 1; }
TRN=$TRN STATE_CKPT=$CK TAG_SUFFIX=${TAG_SUFFIX:-$SUF} python "$HERE/infer_state_v3.py"
