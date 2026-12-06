#!/bin/bash
# Step 3 of methods/3_02_organoid_benchmark_devo.md: one-step inference of a Devo model on one held-out study.
#   HELD=<study> MODE=<f5la|f5zs> SEED=<42|1|2> [STEP=032000] bash run_designA_1step.sh
# Every pair of consecutive days of the study is generated from the real cells of the preceding day (all cells of the study,
# DEVO_ORG_EVAL_ALLCELLS=1).
#   MODE=f5la  the fold model (step 2 of methods/3_02_organoid_benchmark_devo.md) of the fold that holds HELD out, checkpoint STEP (the paper uses 032000)
#   MODE=f5zs  zero-shot: the latent embryo model of Figure 2 (step 30,000) with the stage text embedding switched off
#              (DEVO_NO_TEXT_EMBED=1, the mode in which the embryo model is used in Figure 2)
# The caller exports the latent settings of the checkpoint (see run_fold_eval.sh and run_zs_eval.sh).
# Output: $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_dA_<MODE>_<HELD>_s<SEED>[_s<STEP>]_1s_<HELD>_d<a>_d<b>_unknown.npy
# resources used: 1 GPU; part of the job of run_fold_eval.sh
#SBATCH --job-name=dA1s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1:45:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
HELD=${HELD:?}; MODE=${MODE:?}; SEED=${SEED:-42}; STEP=${STEP:-040000}
ARM=symdrop
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
export PYTHONPATH=$DEVO_PKG:$HERE/modules:$PYTHONPATH
export ORG_PRED_DIR=$DEVO_PAPER_WORK/organoid_disease/fold/preds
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
# The step is part of the name whenever it is not 040000.
NAME="dA_${MODE}_${HELD}_s${SEED}$([ "$STEP" = "040000" ] || echo "_s${STEP}")_1s"
echo "=== one-step  held=$HELD mode=$MODE seed=$SEED name=$NAME ==="
python -u "$HERE/inference/organoid_infer.py" --model_name "$NAME" --model_path "$CKPT" \
  --organ "$HELD" --cond_mode unknown

# Check the output: every pair of consecutive days must have a file.
python - "$HELD" "$NAME" <<'PY'
import os, sys
import organoid_make_testzarr as MZ
held, name = sys.argv[1], sys.argv[2]
pd_ = os.environ["ORG_PRED_DIR"]; pairs = list(MZ.eval_pairs(held))
have = [(a,b) for a,b in pairs
        if os.path.exists(f"{pd_}/pred_{name}_{held}_d{a}_d{b}_unknown.npy")]
print(f"  one-step pairs: {len(have)}/{len(pairs)}")
assert len(have) == len(pairs), f"MISSING one-step pairs: {set(pairs)-set(have)}"
PY
echo "DESIGN_A_1STEP_DONE held=$HELD mode=$MODE seed=$SEED step=$STEP $(date)"
