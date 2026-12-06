#!/bin/bash
# Step 3 of methods/3_02_organoid_benchmark_devo.md: rollout of a Devo model on one held-out study, from its first day.
#   HELD=<study> MODE=<f5la|f5zs> SEED=<42|1|2> [STEP=032000] bash run_designA_eval.sh
# Checkpoints and modes as in run_designA_1step.sh. Frame 0 holds real cells of the first day of the study; every later day is
# generated from the model's own output of the preceding day. The files of the chain are then copied to the name that the
# scorer reads.
# Output: $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_dA_<MODE>_<HELD>_s<SEED>[_s<STEP>]_ro_<HELD>_d<t>_unknown.npy  (one per day after the first)
#         and .../fold/preds/chain/chain_<...>_from<d0>.npy
# resources used: 1 GPU; part of the job of run_fold_eval.sh
#SBATCH --job-name=dAe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
HELD=${HELD:?}; MODE=${MODE:?}; SEED=${SEED:-42}; STEP=${STEP:-040000}
ARM=symdrop
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
export PYTHONPATH=$DEVO_PKG:$HERE/modules:$PYTHONPATH
export ORG_PRED_DIR=$DEVO_PAPER_WORK/organoid_disease/fold/preds; mkdir -p "$ORG_PRED_DIR/chain"
export ORG_ROLLOUT_SAVE_ALL=1
export DEVO_NO_CLIP_GEN=1                       # generated values are not clipped at 0 (convention of the embryo benchmark)
unset DEVO_ZSCORE_STATS DEVO_LEGACY_FC_RATIO || true
export DEVO_ORG_REAL_BASIS=all
export DEVO_SRC_MIN_CELLS=30

case $MODE in
  f5la) FOLD=$(python -c "import organoid_common as OC; print([f'fold{k}' for k,v in OC.ORGANOID_FOLDS.items() if '$HELD' in v][0])" | tail -1)
        CKPT=$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_${ARM}_s${SEED}_orgS_dA_f5la_loo_${FOLD}/model_step${STEP}.pt
        export DEVO_ORG_EVAL_ALLCELLS=1 ;;
  f5zs) CKPT=$DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_latae200r5_s${SEED}/model_step030000.pt
        export DEVO_ORG_EVAL_ALLCELLS=1
        export DEVO_NO_TEXT_EMBED=1 ;;
  *) echo "bad MODE $MODE"; exit 1 ;;
esac
[ -f "$CKPT" ] || { echo "NO_CKPT $CKPT"; exit 1; }
NAME="dA_${MODE}_${HELD}_s${SEED}$([ "$STEP" = "040000" ] || echo "_s${STEP}")"
D0=$(python -c "
import organoid_common as OC
print(OC.alltime_days('$HELD')[0])")
echo "=== rollout  held=$HELD mode=$MODE seed=$SEED  d0=$D0  name=$NAME ==="
ORG_ROLLOUT_START_DAY="$D0" python -u "$HERE/inference/organoid_rollout.py" \
  --model_name "${NAME}_ro" --model_path "$CKPT" --organ "$HELD" --cond_mode unknown

# Check the chain and copy it to the name that the scorer reads.
python - "$HELD" "$NAME" "$D0" <<'PY'
import os, sys, glob, shutil
import organoid_common as OC
held, name, d0 = sys.argv[1], sys.argv[2], int(sys.argv[3])
pd_ = os.environ["ORG_PRED_DIR"]; days = OC.alltime_days(held)
n=0
for t in days[1:]:
    src=f"{pd_}/chain/chain_{name}_ro_{held}_d{t}_unknown_from{d0}.npy"
    if os.path.exists(src):
        shutil.copyfile(src, f"{pd_}/pred_{name}_ro_{held}_d{t}_unknown.npy"); n+=1
print(f"  materialised {n}/{len(days)-1} chain days")
assert n >= len(days)-1, "MISSING rollout chain days"
PY
echo "DESIGN_A_EVAL_DONE held=$HELD mode=$MODE seed=$SEED (predictions only; scoring is step 2 of methods/3_04_organoid_benchmark_scores_and_composition.md) $(date)"
