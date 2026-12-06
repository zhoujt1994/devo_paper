#!/bin/bash
#SBATCH --job-name=zdvi
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:30:00
#SBATCH --requeue
# Step 7 of methods/4b_02_zebrafish_training_and_predictions.md. Devo inference for one trained arm and held-out set (inference/infer_devo_v3.py).
# resources used: 1 GPU, 8 CPU, 48 GB, 4 min (lat_sc, H4).
# Environment: ARM, H, SEED (42, 1, 2; default 42), NAME (default zs_<ARM>_<H>_s<SEED>); DEVO_PKG; PY_DEVO (default: python).
# The method name of seed 42 is <ARM>; seeds 1 and 2 are <ARM>_s1 and <ARM>_s2.
# Inputs:  $DEVO_PAPER_WORK/zebrafish/runs/output_<NAME>/model_step030000.pt (step 2 of methods/4b_02_zebrafish_training_and_predictions.md)
# Outputs: $DEVO_PAPER_WORK/zebrafish/predictions_v3/, $DEVO_PAPER_WORK/zebrafish/models/manifests/
# Usage:   ARM=lat_sc H=H4 SEED=42 bash pipeline/zebrafish/inference/run_devo_infer.sh
set -eo pipefail
: "${ARM:?set ARM}" "${H:?set H}" "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
B=$DEVO_PAPER_WORK/zebrafish; PY=${PY_DEVO:-python}
export PYTHONPATH=$DEVO_PKG:$PYTHONPATH
for v in $(env | grep -o '^DEVO_[A-Z_]*' | grep -v -E '^DEVO_(PKG|PAPER_[A-Z]*)$' || true); do unset $v; done
SEED=${SEED:-42}; NAME=${NAME:-zs_${ARM}_${H}_s${SEED}}; CK=$B/runs/output_$NAME/model_step030000.pt
SUF=""; [ "$SEED" != 42 ] && SUF=_s$SEED
[ -s "$CK" ] || { echo "FATAL: no $CK"; exit 1; }
$PY "$HERE/infer_devo_v3.py" --ckpt "$CK" --arm $ARM --holdout $H --tag_suffix "$SUF"
