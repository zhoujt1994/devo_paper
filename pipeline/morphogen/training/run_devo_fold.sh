#!/bin/bash
# Step 3 of methods/4a_04_morphogen_cross_validation.md: Devo on one leave-factor-set-out fold (training and inference).
#
# Recipe (the same in every Devo launcher of this pipeline): random initialization, gene size 1980, flow matching,
# source condition mode `isolated`, delta-u condition, moment loss weight 1.0, learning rate 1e-4, batch 256,
# 10,000 steps (the learning rate reaches 0 at step 10,000), stage dropout 0.3 and 0.3 through the environment.
# The checkpoint model_step010000.pt (not the EMA weights) is used for inference; the sampler seed is 0.
# The training script resumes from the newest model_step*.pt (saved every 5,000 steps); inference is skipped when
# its three output files exist.
#
# Inputs:  $MORPH_CV/data/fold<FOLD>/morphogen_{train,test}_fold<FOLD>.zarr (step 2 of methods/4a_04_morphogen_cross_validation.md), $MORPH_GF_TABLE (step 5 of methods/4a_01_morphogen_panels_design_and_split.md), the stage tables $MORPH_STAGE_U and $MORPH_STAGE_EMBED, $MORPH_DS/GPT_embeddings_{species,drug,disease}.tsv.
# Outputs: $MORPH_CV/devo/output_hoct_symdrop_morph_cv_fold<FOLD>[_s<SEED>]/model_step010000.pt;
#          $MORPH_CV/devo/results_fold<FOLD>[_s<SEED>]/step010000/morphogen_test_{generated,true,ctrl}_adata.h5ad
# Environment: FOLD (0 to 4), SEED (42, 7, 13), STEPS, SAVE_INT, LR.
# Resources used: 1 GPU, 12 CPUs, 48 GB; about 1 h per run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
CV=$MORPH_CV
FOLD=${FOLD:-$SLURM_ARRAY_TASK_ID}
export PYTHONDONTWRITEBYTECODE=1
export DEVO_STAGE_U_PATH=$MORPH_STAGE_U
export DEVO_STAGE_EMBED_PATH=$MORPH_STAGE_EMBED
export DEVO_EXCLUDE_STAGES="embryonic day 8.55"
unset DEVO_ZSCORE_STATS || true
unset DEVO_NO_TEXT_EMBED || true
export DEVO_TRAIN_SPLIT_ONLY=1
export DEVO_P_STAGE_TEXT_DROP=0.3
export DEVO_P_STAGE_U_DROP=0.3
export DEVO_GF_EMBED_PATH=$MORPH_GF_TABLE
unset DEVO_STOP_STEP DEVO_INLINE_INFERENCE MORPH_ANCHOR || true
export MORPH_ZARR=$CV/data/fold${FOLD}/morphogen_train_fold${FOLD}.zarr
export MORPH_TEST_ZARR=$CV/data/fold${FOLD}/morphogen_test_fold${FOLD}.zarr
export MORPH_TRAIN_ZARR=$MORPH_ZARR
export GF_CHECK_ZARR=$MORPH_ZARR
[ -d "$MORPH_ZARR" ] && [ -d "$MORPH_TEST_ZARR" ] || { echo "missing fold zarrs" >&2; exit 1; }
STEPS=${STEPS:-10000}; SAVE_INT=${SAVE_INT:-5000}; SEED=${SEED:-42}; LR=${LR:-1e-4}
morph_cd "$CV/devo"; mkdir -p "$CV/logs"
python "$MORPH_PIPE/lib/check_gf_table.py"
SUF=""; if [ "$SEED" != "42" ]; then SUF="_s${SEED}"; fi   # seed 42 has no seed suffix
NAME=hoct_symdrop_morph_cv_fold${FOLD}${SUF}
OUT=output_${NAME}
echo "=== $NAME host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} ($(date)) steps=$STEPS lr=$LR seed=$SEED save=$SAVE_INT ==="
env | grep -E '^(DEVO_|MORPH_)' | sort > $CV/logs/devo_fold${FOLD}${SUF}_env.txt
if [ ! -f "$OUT/model_step$(printf '%06d' $STEPS).pt" ]; then
  python "$MORPH_PIPE/training/train_otv4_ar_hoct.py" --name "$NAME" --data morphogen1980_v3 --gene_size 1980 \
      --flow_matching true --source_cond_mode isolated --residual_target false \
      --delta_u_cond true --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
      --lambda_moment 1.0 --lr "$LR" --batch_size 256 \
      --steps "$STEPS" --save_interval "$SAVE_INT" --seed "$SEED"
fi
CKPT=$OUT/model_step$(printf '%06d' $STEPS).pt
[ -f "$CKPT" ] || { echo "ERROR: $CKPT not written" >&2; exit 1; }
RES=$CV/devo/results_fold${FOLD}${SUF}/step$(printf '%06d' $STEPS)
if [ ! -f "$RES/morphogen_test_ctrl_adata.h5ad" ]; then
  mkdir -p "$RES"
  export DEVO_MORPH_RESULTS="$RES" DEVO_MORPH_PANEL=1980
  python "$MORPH_PIPE/inference/eval_fm_morphogen.py" --model_path "$CKPT" --tag "mcv_fold${FOLD}${SUF}" \
      --out_dir "$RES" --panel 1980 --split v3
fi
n=$(ls "$RES"/morphogen_test_{generated,true,ctrl}_adata.h5ad 2>/dev/null | wc -l)
[ "$n" = 3 ] || { echo "ERROR: expected 3 adatas in $RES, found $n" >&2; exit 1; }
echo "=== DEVO_FOLD_DONE fold=$FOLD seed=$SEED ($(date)) ==="
