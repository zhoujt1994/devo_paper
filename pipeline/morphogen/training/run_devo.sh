#!/bin/bash
# Step 3 of methods/4a_02_morphogen_heldout_combinations.md: Devo on the deployed split with random or OT pairing, in gene space or in
# latent space (runs random_s*, ot_s*, lat_random_s*, lat_ot_s*; Figure 4B, 4C and S10 draw random_s42, s7, s13).
#
# Recipe (the same in every Devo launcher of this pipeline): random initialization, gene size 1980, flow matching,
# source condition mode `isolated`, delta-u condition, moment loss weight 1.0, learning rate 1e-4, batch 256,
# 10,000 steps (the learning rate reaches 0 at step 10,000), stage dropout 0.3 and 0.3 through the environment.
# The checkpoint model_step010000.pt (not the EMA weights) is used for inference; the sampler seed is 0.
# LAT=1: latent model (DEVO_LATENT=ae, 200 dimensions, reconstruction weight 5, basis of step 2 of methods/4a_02_morphogen_heldout_combinations.md).
# Checkpoints are saved every 1,000 steps; a loop keeps the 2 newest; at the end only model_step010000.pt is kept.
#
# Inputs:  $MORPH_OTM/data/morph_train_<ARM>.zarr (step 1 of methods/4a_02_morphogen_heldout_combinations.md), the deployed test zarr (step 6 of methods/4a_01_morphogen_panels_design_and_split.md), for LAT=1 the basis
#          (step 2 of methods/4a_02_morphogen_heldout_combinations.md), $MORPH_GF_TABLE (step 5 of methods/4a_01_morphogen_panels_design_and_split.md), the stage tables $MORPH_STAGE_U and $MORPH_STAGE_EMBED, $MORPH_DS/GPT_embeddings_{species,drug,disease}.tsv.
# Outputs: $MORPH_OTM/devo/output_hoct_symdrop_otm_[lat_]<ARM>_s<SEED>/model_step010000.pt;
#          $MORPH_OTM/devo/results_[lat_]<ARM>_s<SEED>/step010000/morphogen_test_{generated,true,ctrl}_adata.h5ad
# Environment: ARM=random|ot, SEED (42, 7, 13), LAT=0|1, STEPS, SAVE_INT, LR, SKIP_EVAL.
# Resources used: 1 GPU, 12 CPUs, 48 GB; about 1 h 5 min per run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
H=$MORPH_OTM
CV=$MORPH_CV
ARM=${ARM:?ARM=random|ot}; SEED=${SEED:-42}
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
# LAT=1: the latent recipe of the embryo model (DEVO_LATENT=ae, K=200, REC=5), with the basis of the training
# cells of this split (data_prep/build_latent_basis.py). Set for training and for inference.
LAT=${LAT:-0}; LP=""
unset DEVO_LATENT DEVO_LATENT_K DEVO_LATENT_REC DEVO_LATENT_BASIS DEVO_LATENT_NORM DEVO_LATENT_SRC DEVO_LATENT_DELTA_DECODE DEVO_LATENT_JOINT DEVO_LATENT_WARMUP || true
if [ "$LAT" = 1 ]; then
  export DEVO_LATENT=ae DEVO_LATENT_K=200 DEVO_LATENT_REC=5 DEVO_LATENT_BASIS=$H/latent/basis_morph_deployed_train.npz
  [ -s "$DEVO_LATENT_BASIS" ] || { echo "NO BASIS $DEVO_LATENT_BASIS" >&2; exit 1; }
  LP="lat_"
fi
export MORPH_ZARR=${MORPH_ZARR_OVERRIDE:-$H/data/morph_train_${ARM}.zarr}
export MORPH_TEST_ZARR=${MORPH_TEST_OVERRIDE:-$MORPH_DS/devo_testsets/morphogen_test_sets2_panel1980_v3.zarr}
export MORPH_TRAIN_ZARR=$MORPH_ZARR
export GF_CHECK_ZARR=$H/data/morph_train_${ARM}.zarr   # the full arm zarr, also for a smoke run
[ -d "$MORPH_ZARR" ] && [ -d "$MORPH_TEST_ZARR" ] || { echo "missing zarrs" >&2; exit 1; }
STEPS=${STEPS:-10000}; SAVE_INT=${SAVE_INT:-1000}; LR=${LR:-1e-4}
morph_cd "$H/devo"; mkdir -p "$H/logs"
python "$MORPH_PIPE/lib/check_gf_table.py"
NAME=hoct_symdrop_otm_${LP}${ARM}_s${SEED}${NAME_SUF:-}
OUT=output_${NAME}
mkdir -p $OUT
echo "=== $NAME host=$(hostname) job=${SLURM_JOB_ID:-} gpu=${CUDA_VISIBLE_DEVICES:-none} ($(date)) steps=$STEPS lr=$LR seed=$SEED save=$SAVE_INT ==="
env | grep -E '^(DEVO_|MORPH_)' | sort > $H/logs/devo_${LP}${ARM}_s${SEED}${NAME_SUF:-}_env.txt
FINAL=$OUT/model_step$(printf '%06d' $STEPS).pt
prune () {  # keep 2 newest of each family, never the final (|| true: an empty pipeline must not kill the loop under set -e)
  for fam in model_step model_0.9999_step opt; do
    ls -1 $OUT/${fam}*.pt 2>/dev/null | grep -E "/${fam}[0-9]+\.pt$" | sort | head -n -2 | grep -v "$FINAL" | xargs -r rm -f || true
  done
}
if [ ! -f "$FINAL" ]; then
  ( while true; do sleep 60; prune; done ) & PR=$!
  python "$MORPH_PIPE/training/train_otv4_ar_hoct.py" --name "$NAME" --data morphogen1980_v3 --gene_size 1980 \
      --flow_matching true --source_cond_mode isolated --residual_target false \
      --delta_u_cond true --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
      --lambda_moment 1.0 --lr "$LR" --batch_size 256 \
      --steps "$STEPS" --save_interval "$SAVE_INT" --seed "$SEED"
  kill $PR || true
fi
[ -f "$FINAL" ] || { echo "ERROR: $FINAL not written" >&2; exit 1; }
RES=$H/devo/results_${LP}${ARM}_s${SEED}${NAME_SUF:-}/step$(printf '%06d' $STEPS)
[ "${SKIP_EVAL:-0}" = 1 ] && { echo "SKIP_EVAL"; exit 0; }
if [ ! -f "$RES/morphogen_test_ctrl_adata.h5ad" ]; then
  mkdir -p "$RES"
  export DEVO_MORPH_RESULTS="$RES" DEVO_MORPH_PANEL=1980
  python "$MORPH_PIPE/inference/eval_fm_morphogen.py" --model_path "$FINAL" --tag "otm_${LP}${ARM}_s${SEED}" \
      --out_dir "$RES" --panel 1980 --split v3
fi
n=$(ls "$RES"/morphogen_test_{generated,true,ctrl}_adata.h5ad 2>/dev/null | wc -l)
[ "$n" = 3 ] || { echo "ERROR: expected 3 adatas in $RES, found $n" >&2; exit 1; }
# keep only the scored non-EMA checkpoint
find $OUT -maxdepth 1 -name '*.pt' ! -name "$(basename $FINAL)" -delete
echo "=== OTM_DEVO_DONE lat=$LAT arm=$ARM seed=$SEED ($(date)) ==="
