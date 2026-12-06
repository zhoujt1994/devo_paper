#!/bin/bash
# Step 2 of methods/3_03_organoid_benchmark_comparison_methods.md: Copy and Linear floors of the five-fold benchmark for one study or for all 20 held-out
# studies (inference/organoid_baselines_designA.py). One-step with the fit thr15, rollout with the global fit.
# The test zarrs of the study (all cells basis) are built on demand by modules/organoid_make_testzarr.py.
#
# Inputs   organoid cache (step 1 of methods/3_03_organoid_benchmark_comparison_methods.md); atlas files through modules/organoid_common.py
# Outputs  $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5_{copy,dtlinthr15ct,dtlinthr15pop}_<study>_d<a>_d<b>_unknown.npy
#          $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5_{copy,dtlinct,dtlinpop}_<study>_d<t>_unknown.npy
# Resources used per study: 4 CPUs, 14 GB peak memory (48 GB requested), 27 minutes (brain_pau, 12 transitions,
# test zarrs built in the same job).
#
#   bash inference/fold_bl_run_floors.sh              # all 20 studies, one after the other
#   bash inference/fold_bl_run_floors.sh brain_pau    # one study
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"
PY=${DEVO_PY:-python}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
export DEVO_ORG_REAL_BASIS=all DEVO_ORG_EVAL_ALLCELLS=1 DEVO_BL_PREFIX=f5_
export ORG_PRED_DIR="${ORG_PRED_DIR:-$DEVO_PAPER_WORK/organoid_disease/fold/preds}"
if [ $# -ge 1 ]; then STUDIES="$*"; else
  STUDIES=$($PY -c "import sys; sys.path.insert(0, '$G/modules'); import organoid_common as OC; print(' '.join(s for f in OC.ORGANOID_FOLDS.values() for s in f))" | tail -1)
  [ "$(echo $STUDIES | wc -w)" -eq 20 ] || { echo "expected 20 studies, got: $STUDIES"; exit 1; }
fi
for s in $STUDIES; do
  $PY -u "$G/inference/organoid_baselines_designA.py" --study "$s" --mode onestep --fit thr15
  $PY -u "$G/inference/organoid_baselines_designA.py" --study "$s" --mode rollout
  echo "F5BL_DONE $s"
done
