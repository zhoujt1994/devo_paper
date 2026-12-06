#!/bin/bash
#SBATCH --job-name=zs_tc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --requeue
# Step 1 of methods/4b_05_zebrafish_tissue_defects.md. Time-course inference for Figure 4I (inference/infer_devo_tc.py): Devo lat_sc,
# held-out set H4. resources used: 1 GPU, 8 CPU, 48 GB, a few minutes per seed.
# Environment: SEED (42 | 1 | 2); DEVO_PKG; PY_DEVO (default: python).
# Inputs:  $DEVO_PAPER_WORK/zebrafish/runs/output_zs_lat_sc_H4_s<SEED>/model_step030000.pt (step 2 of methods/4b_02_zebrafish_training_and_predictions.md)
# Outputs: $DEVO_PAPER_WORK/zebrafish/predictions_tc/tc_lat_sc_s<SEED>_<ko>_t<hpf>.npy (21 files per seed)
# Usage:   for s in 42 1 2; do SEED=$s bash pipeline/zebrafish/inference/run_devo_tc.sh; done
set -eo pipefail
: "${SEED:?set SEED}" "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
B=$DEVO_PAPER_WORK/zebrafish; PY=${PY_DEVO:-python}
export PYTHONPATH=$DEVO_PKG:$PYTHONPATH
for v in $(env | grep -o '^DEVO_[A-Z_]*' | grep -v -E '^DEVO_(PKG|PAPER_[A-Z]*)$' || true); do unset $v; done
CK=$B/runs/output_zs_lat_sc_H4_s${SEED}/model_step030000.pt
[ -s "$CK" ] || { echo "FATAL: no $CK"; exit 1; }
$PY "$HERE/infer_devo_tc.py" --ckpt "$CK" --seed_tag s$SEED
