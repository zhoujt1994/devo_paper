#!/bin/bash
#SBATCH --job-name=zcf
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --requeue
# Steps 5 (MODE=train) and 9 (MODE=predict) of methods/4b_02_zebrafish_training_and_predictions.md. CellFlow on one zebrafish training (TRN).
# resources used: 1 GPU, 8 CPU, 96 GB; training 41 min for 80,000 iterations (H4S2), prediction 1 min.
#
# Environment: MODE (train | predict), TRN (H1S1 | H2S1 | H2strictS1 | H1S2 | H3S3 | H4S3 | H4S2),
#              CF_SEED (0 = run name without suffix, the first seed; 1; 2), TOTAL (default 80000), CHUNK (default 20000).
#              PY_CELLFLOW = python of the CellFlow environment (default: python).
# Training resumes from cellflow/<TRN>/rolling after a preemption.
# Inputs / outputs: see training/cf_zscape.py.
# Usage:   MODE=train TRN=H4S2 CF_SEED=1 bash pipeline/zebrafish/training/run_cf.sh
#          MODE=predict TRN=H4S2 CF_SEED=1 bash pipeline/zebrafish/training/run_cf.sh
set -eo pipefail
: "${MODE:?set MODE}" "${TRN:?set TRN}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
PY=${PY_CELLFLOW:-python}
export CF_EARLY_STOP=${CF_EARLY_STOP:-0} CF_SEED=${CF_SEED:-0}
echo "=== CF $MODE $TRN seed=$CF_SEED $(hostname) $(date) ==="
if [ "$MODE" = train ]; then $PY "$HERE/cf_zscape.py" train $TRN ${TOTAL:-80000} ${CHUNK:-20000}; else $PY "$HERE/cf_zscape.py" predict $TRN; fi
