#!/bin/bash
# Step 4 of methods/3_02_organoid_benchmark_devo.md: zero-shot use of the Devo embryo model on the organoid studies (Figure S9C).
#   FOLD=<1-5> SEED=<42|1|2> bash run_zs_eval.sh
# The model is the latent embryo model of Figure 2 (run v2u_hoct_symdrop_latae200r5_s<SEED>, step 30,000), without any organoid
# training; the folds only split the work, the model is the same for all folds. Mode f5zs: stage text embedding off
# (DEVO_NO_TEXT_EMBED=1, set in run_designA_1step.sh and run_designA_eval.sh).
# Latent settings of that model: DEVO_LATENT=ae, K=200, the basis of the embryo training data; DEVO_LATENT_REC is not set.
# resources used: 1 GPU, 8 CPUs, 128 GB requested (7 GB peak); 14 min for fold 1
#SBATCH --job-name=f5zs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --requeue
set -e; set -o pipefail      # a failing inference step must fail the job (its output is filtered by grep)
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
FOLD=${FOLD:?}; SEED=${SEED:?}; MODE=f5zs
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
A=$DEVO_PAPER_WORK/organoid_disease/fold
export PYTHONPATH=$DEVO_PKG:$HERE/modules:$PYTHONPATH
export DEVO_LATENT=ae DEVO_LATENT_K=200 DEVO_LATENT_BASIS=${DEVO_EMBRYO_BASIS:-$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz}
unset DEVO_LATENT_REC || true
[ -s "$DEVO_LATENT_BASIS" ] || { echo "NO BASIS $DEVO_LATENT_BASIS"; exit 1; }
echo "[env] MODE=$MODE"; env | grep "^DEVO_" | sort | sed "s/^/[env] /"
ST=$(python -c "import organoid_common as OC; print(' '.join(OC.ORGANOID_FOLDS[$FOLD]))" | tail -1)
n=0
for H in $ST; do
  LAST=$(python -c "import organoid_common as OC; print(OC.alltime_days('$H')[-1])" | tail -1)
  N="dA_${MODE}_${H}_s${SEED}"
  if [ -s $A/preds/pred_${N}_ro_${H}_d${LAST}_unknown.npy ] && ls $A/preds/pred_${N}_1s_${H}_d*_d${LAST}_unknown.npy >/dev/null 2>&1; then echo "skip $H (done)"; n=$((n+1)); continue; fi
  HELD=$H MODE=$MODE SEED=$SEED bash $HERE/inference/run_designA_1step.sh | grep -a "===\|DONE\|NO_CKPT\|Traceback\|rror\|pairs:"
  HELD=$H MODE=$MODE SEED=$SEED bash $HERE/inference/run_designA_eval.sh | grep -a "===\|DONE\|NO_CKPT\|materialised\|Traceback\|rror"
  n=$((n+1)); done
echo "ZS_EVAL_DONE fold$FOLD s$SEED $MODE studies=$n"
