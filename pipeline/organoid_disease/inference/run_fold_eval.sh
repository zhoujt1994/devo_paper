#!/bin/bash
# Step 3 of methods/3_02_organoid_benchmark_devo.md for one fold model: one-step inference and rollout on every held-out
# study of the fold.
#   FOLD=<1-5> SEED=<42|1|2> STEP=<024000|032000|040000> bash run_fold_eval.sh
# The paper uses STEP=032000. The checkpoint rule of code/organoid_disease/fold_grid.py compares 024000, 032000 and 040000, so
# the score tables hold all three.
# The latent settings must equal those of the training (step 2 of methods/3_02_organoid_benchmark_devo.md): DEVO_LATENT=ae, K=100, REC=1.0, basis of the fold.
# A study whose rollout file of the last day exists is skipped, so a restarted job resumes.
# resources used: 1 GPU, 8 CPUs, 128 GB requested (8 GB peak); 11 to 14 min per fold, seed and step
#SBATCH --job-name=f5ev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
FOLD=${FOLD:?}; SEED=${SEED:?}; STEP=${STEP:-032000}; MODE=f5la
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
A=$DEVO_PAPER_WORK/organoid_disease/fold
export PYTHONPATH=$DEVO_PKG:$HERE/modules:$PYTHONPATH
export DEVO_LATENT=ae DEVO_LATENT_K=100 DEVO_LATENT_REC=1.0 DEVO_LATENT_BASIS=$A/bases/basis_fold${FOLD}.npz
[ -s "$DEVO_LATENT_BASIS" ] || { echo "NO BASIS $DEVO_LATENT_BASIS"; exit 1; }
ST=$(python -c "import organoid_common as OC; print(' '.join(OC.ORGANOID_FOLDS[$FOLD]))" | tail -1)
n=0
for H in $ST; do
  LAST=$(python -c "import organoid_common as OC; print(OC.alltime_days('$H')[-1])" | tail -1)
  N="dA_${MODE}_${H}_s${SEED}$([ "$STEP" = "040000" ] || echo "_s${STEP}")"
  if [ -s $A/preds/pred_${N}_ro_${H}_d${LAST}_unknown.npy ] && ls $A/preds/pred_${N}_1s_${H}_d*_d${LAST}_unknown.npy >/dev/null 2>&1; then echo "skip $H (done)"; n=$((n+1)); continue; fi
  HELD=$H MODE=$MODE SEED=$SEED STEP=$STEP bash $HERE/inference/run_designA_1step.sh | grep -a "===\|DONE\|NO_CKPT\|Traceback\|rror"
  HELD=$H MODE=$MODE SEED=$SEED STEP=$STEP bash $HERE/inference/run_designA_eval.sh | grep -a "===\|DONE\|NO_CKPT\|materialised\|Traceback\|rror"
  n=$((n+1)); done
echo "FOLD_EVAL_DONE $MODE fold$FOLD s$SEED step$STEP studies=$n"
