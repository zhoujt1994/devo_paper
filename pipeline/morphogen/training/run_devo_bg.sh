#!/bin/bash
# Step 3 of methods/4a_03_morphogen_background_transfer.md: Devo on one hold-out of the induction-background transfer.
#
# Recipe (the same in every Devo launcher of this pipeline): random initialization, gene size 1980, flow matching,
# source condition mode `isolated`, delta-u condition, moment loss weight 1.0, learning rate 1e-4, batch 256,
# 10,000 steps (the learning rate reaches 0 at step 10,000), stage dropout 0.3 and 0.3 through the environment.
# The checkpoint model_step010000.pt (not the EMA weights) is used for inference; the sampler seed is 0.
# Checkpoints are saved every 1,000 steps and a loop keeps the 2 newest of each kind.
#
# Inputs:  $MORPH_BG/data/<DIR>_fold<FOLD>/morphogen_{train,test}_<DIR>_fold<FOLD>.zarr (step 2 of methods/4a_03_morphogen_background_transfer.md), $MORPH_GF_TABLE (step 5 of methods/4a_01_morphogen_panels_design_and_split.md), the stage tables $MORPH_STAGE_U and $MORPH_STAGE_EMBED, $MORPH_DS/GPT_embeddings_{species,drug,disease}.tsv.
# Outputs: $MORPH_BG/devo/output_hoct_symdrop_morph_bg_<DIR>_fold<FOLD>[_s<SEED>]/model_step010000.pt;
#          $MORPH_BG/devo/results_<DIR>_fold<FOLD>[_s<SEED>]/step010000/morphogen_test_{generated,true,ctrl}_adata.h5ad
# Environment: DIR=NGN2_to_ASCL1|ASCL1_to_NGN2, FOLD (0 to 4), SEED (42, 7, 13), STEPS, SAVE_INT, LR.
# Resources used: 1 GPU, 12 CPUs, 48 GB; about 1 h per run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
CV=$MORPH_BG
FOLD=${FOLD:?set FOLD}; DIR=${DIR:?set DIR}; TAG=${DIR}_fold${FOLD}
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
export MORPH_ZARR=$CV/data/${TAG}/morphogen_train_${TAG}.zarr
export MORPH_TEST_ZARR=$CV/data/${TAG}/morphogen_test_${TAG}.zarr
export MORPH_TRAIN_ZARR=$MORPH_ZARR
export GF_CHECK_ZARR=$MORPH_ZARR
[ -d "$MORPH_ZARR" ] && [ -d "$MORPH_TEST_ZARR" ] || { echo "missing fold zarrs" >&2; exit 1; }
STEPS=${STEPS:-10000}; SAVE_INT=${SAVE_INT:-1000}; SEED=${SEED:-42}; LR=${LR:-1e-4}
morph_cd "$CV/devo"; mkdir -p "$CV/logs"
python "$MORPH_PIPE/lib/check_gf_table.py"
SUF=""; if [ "$SEED" != "42" ]; then SUF="_s${SEED}"; fi   # seed 42 has no seed suffix
NAME=hoct_symdrop_morph_bg_${TAG}${SUF}
OUT=output_${NAME}
echo "=== $NAME host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} ($(date)) steps=$STEPS lr=$LR seed=$SEED save=$SAVE_INT ==="
env | grep -E '^(DEVO_|MORPH_)' | sort > $CV/logs/devo_${TAG}${SUF}_env.txt
# One save is about 3.9 GB. Every 60 s keep only the 2 newest saves of each kind (the newest may still be
# in writing). The final step is never deleted.
[ -n "$OUT" ] && mkdir -p "$CV/devo/$OUT"
( set +euo pipefail   # an empty grep must not stop the loop
  while sleep 60; do
    for fam in model_step model_0.9999_step opt; do
      ls -1 "$CV/devo/$OUT"/${fam}[0-9]*.pt 2>/dev/null | sort | head -n -2 \
        | grep -v "model_step$(printf '%06d' $STEPS).pt" | xargs -r rm -f -- || true
    done
  done ) &
PRUNER=$!
trap 'kill $PRUNER 2>/dev/null || true' EXIT
if [ ! -f "$OUT/model_step$(printf '%06d' $STEPS).pt" ]; then
  python "$MORPH_PIPE/training/train_otv4_ar_hoct.py" --name "$NAME" --data morphogen1980_v3 --gene_size 1980 \
      --flow_matching true --source_cond_mode isolated --residual_target false \
      --delta_u_cond true --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
      --lambda_moment 1.0 --lr "$LR" --batch_size 256 \
      --steps "$STEPS" --save_interval "$SAVE_INT" --seed "$SEED"
fi
CKPT=$OUT/model_step$(printf '%06d' $STEPS).pt
[ -f "$CKPT" ] || { echo "ERROR: $CKPT not written" >&2; exit 1; }
RES=$CV/devo/results_${TAG}${SUF}/step$(printf '%06d' $STEPS)
if [ ! -f "$RES/morphogen_test_ctrl_adata.h5ad" ]; then
  mkdir -p "$RES"
  export DEVO_MORPH_RESULTS="$RES" DEVO_MORPH_PANEL=1980
  python "$MORPH_PIPE/inference/eval_fm_morphogen.py" --model_path "$CKPT" --tag "mbg_${TAG}${SUF}" \
      --out_dir "$RES" --panel 1980 --split v3
fi
n=$(ls "$RES"/morphogen_test_{generated,true,ctrl}_adata.h5ad 2>/dev/null | wc -l)
[ "$n" = 3 ] || { echo "ERROR: expected 3 adatas in $RES, found $n" >&2; exit 1; }
kill $PRUNER 2>/dev/null || true
# keep only the scored non-EMA checkpoint
for f in "$CV/devo/$OUT"/model.pt "$CV/devo/$OUT"/model_0.9999*.pt "$CV/devo/$OUT"/opt*.pt "$CV/devo/$OUT"/model_best*.pt; do [ -e "$f" ] && rm -f -- "$f"; done
ls -1 "$CV/devo/$OUT"/model_step*.pt | grep -v "model_step$(printf '%06d' $STEPS).pt" | xargs -r rm -f -- || true
echo "=== DEVO_FOLD_DONE tag=$TAG seed=$SEED ($(date)) ==="
