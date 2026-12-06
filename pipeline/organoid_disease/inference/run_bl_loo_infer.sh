#!/bin/bash
# Step 5 of methods/3_03_organoid_benchmark_comparison_methods.md: STATE or CellFlow inference on the studies of the organoid five-fold benchmark, one-step
# (LOO_MODE=onestep, from the real preceding day) or rollout (LOO_MODE=rollout, iterative from the first day).
# Called in the training jobs (steps 3 and 4 of methods/3_03_organoid_benchmark_comparison_methods.md) and by the zero-shot launcher (step 6 of methods/3_03_organoid_benchmark_comparison_methods.md). Predictions only; the
# scoring is step 2 of methods/3_04_organoid_benchmark_scores_and_composition.md.
#
# Inputs   METHOD=cf|state, TAG (prediction tag), CKPT, STUDIES (space-separated); for STATE also MD (run folder)
#          and PF (pert_features.pt that the model was trained with)
#          $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5_copy_<study>_*.npy  (source cells, step 2 of methods/3_03_organoid_benchmark_comparison_methods.md)
# Outputs  $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_<TAG>_{1s,ro}_<study>_*.npy and .prov.json
# Resources used: 1 GPU, 8 CPUs, 11 GB peak memory; 3 to 6 minutes for 20 studies, both modes.
#
#   LOO_MODE=onestep METHOD=cf TAG=f5cfzs_s0 CKPT=<pkl> STUDIES="brain_pau ..." bash inference/run_bl_loo_infer.sh
#   LOO_MODE=rollout METHOD=state TAG=f5stzs_s42 MD=<run dir> CKPT=<ckpt> PF=<pert_features.pt> STUDIES="..." bash inference/run_bl_loo_infer.sh
set -e
METHOD=${METHOD:?cf|state}; TAG=${TAG:?}; STUDIES=${STUDIES:?set STUDIES}
source "$(dirname "${BASH_SOURCE[0]}")/../../baselines/lib/paths.sh"      # sources pipeline/env.sh; defines BL_HOME, STATE_BIN, CELLFLOW_PY
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"
export LOO_MODE=${LOO_MODE:-onestep}
export BASE_SHARED_U=1 BASE_SRC_COND=0 DEVO_BL_PREFIX=f5_
if [ "$METHOD" = cf ]; then
  CF_CKPT="${CKPT:?}" CF_TAG=$TAG CF_STUDIES="$STUDIES" $CELLFLOW_PY "$G/inference/cellflow_loo_infer.py"
else
  STATE_MD="${MD:?}" STATE_CKPT="${CKPT:?}" STATE_PERT_FEATURES="${PF:?}" STATE_USE_LATENT=1 STATE_TAG_LOO=$TAG STATE_STUDIES="$STUDIES" ${STATE_BIN:+$STATE_BIN/}python "$G/inference/state_loo_infer.py"
fi
echo "BL_LOO_DONE $METHOD $TAG (predictions only)"
