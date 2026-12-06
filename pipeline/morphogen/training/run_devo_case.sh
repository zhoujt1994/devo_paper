#!/bin/bash
# Step 4 of methods/4a_06_morphogen_heldout_dose.md: Devo on one unseen-dose case (training and three inference passes).
#
# Recipe (the same in every Devo launcher of this pipeline): random initialization, gene size 1980, flow matching,
# source condition mode `isolated`, delta-u condition, moment loss weight 1.0, learning rate 1e-4, batch 256,
# 10,000 steps (the learning rate reaches 0 at step 10,000), stage dropout 0.3 and 0.3 through the environment.
# The checkpoint model_step010000.pt (not the EMA weights) is used for inference; the sampler seed is 0.
#   ARM=gene : random pairs within the plate (train_random.zarr), gene space.
#   ARM=lat  : OT pairs (train_ot.zarr), latent model (DEVO_LATENT=ae, 200 dimensions, reconstruction weight 5,
#              basis of the training cells of the case).
# The training script is training/train_otv4_ar_hoct_atomic.py (atomic checkpoint files, resume from the newest
# loadable step). Inference runs three times on the same test zarr with DEVO_GF_EMBED_PATH = the base table
# (`table`), gf_cont.tsv (`cont`) and gf_soft.tsv (`soft`) of step 3 of methods/4a_06_morphogen_heldout_dose.md. Figure S10F uses ARM=gene with `cont`.
#
# Inputs:  $MORPH_DOSE/data/<tag>/ (steps 2 and 3 of methods/4a_06_morphogen_heldout_dose.md), $MORPH_GF_TABLE (step 5 of methods/4a_01_morphogen_panels_design_and_split.md), the stage tables $MORPH_STAGE_U and $MORPH_STAGE_EMBED, $MORPH_DS/GPT_embeddings_{species,drug,disease}.tsv.
# Outputs: $MORPH_DOSE/devo/output_mdo_<tag>_<ARM>_s<SEED>/model_step010000.pt;
#          $MORPH_DOSE/devo/results_mdo_<tag>_<ARM>_s<SEED>/<table|cont|soft>/morphogen_test_{generated,true,ctrl}_adata.h5ad
# Environment: CASE=<FACTOR>:<level>, ARM=gene|lat, SEED (42, 7, 13), STEPS, SAVE_INT, LR.
# Resources used: 1 GPU, 12 CPUs, 48 GB; about 1 h per run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
MD=$MORPH_DOSE
CASE=${CASE:?}; ARM=${ARM:?gene|lat}; SEED=${SEED:-42}
F=${CASE%%:*}; L=${CASE##*:}
TAG=$(python -c "print('${F}'.lower()+f'{float(\"${L}\"):g}')")
D=$MD/data/$TAG
export PYTHONDONTWRITEBYTECODE=1
export DEVO_STAGE_U_PATH=$MORPH_STAGE_U
export DEVO_STAGE_EMBED_PATH=$MORPH_STAGE_EMBED
export DEVO_EXCLUDE_STAGES="embryonic day 8.55"
unset DEVO_ZSCORE_STATS DEVO_NO_TEXT_EMBED DEVO_STOP_STEP DEVO_INLINE_INFERENCE MORPH_ANCHOR DEVO_EVAL_SEED || true
export DEVO_TRAIN_SPLIT_ONLY=1
export DEVO_P_STAGE_TEXT_DROP=0.3
export DEVO_P_STAGE_U_DROP=0.3
GF_TABLE=$MORPH_GF_TABLE
export DEVO_GF_EMBED_PATH=$GF_TABLE
unset DEVO_LATENT DEVO_LATENT_K DEVO_LATENT_REC DEVO_LATENT_BASIS DEVO_LATENT_NORM DEVO_LATENT_SRC DEVO_LATENT_DELTA_DECODE DEVO_LATENT_JOINT DEVO_LATENT_WARMUP || true
if [ "$ARM" = lat ]; then
  export DEVO_LATENT=ae DEVO_LATENT_K=200 DEVO_LATENT_REC=5 DEVO_LATENT_BASIS=$D/basis.npz
  [ -s "$DEVO_LATENT_BASIS" ] || { echo "NO BASIS $DEVO_LATENT_BASIS" >&2; exit 1; }
  export MORPH_ZARR=$D/train_ot.zarr
elif [ "$ARM" = gene ]; then
  export MORPH_ZARR=$D/train_random.zarr
else
  echo "bad ARM $ARM" >&2; exit 1
fi
export MORPH_TEST_ZARR=$D/test.zarr MORPH_TRAIN_ZARR=$MORPH_ZARR GF_CHECK_ZARR=$MORPH_ZARR
[ -d "$MORPH_ZARR" ] && [ -d "$MORPH_TEST_ZARR" ] || { echo "missing zarrs" >&2; exit 1; }
for v in cont soft; do [ -s $D/gf_$v.tsv ] || { echo "missing $D/gf_$v.tsv" >&2; exit 1; }; done
STEPS=${STEPS:-10000}; SAVE_INT=${SAVE_INT:-1000}; LR=${LR:-1e-4}
morph_cd "$MD/devo"; mkdir -p "$MD/logs"
python "$MORPH_PIPE/lib/check_gf_table.py"
NAME=mdo_${TAG}_${ARM}_s${SEED}
OUT=output_${NAME}
mkdir -p $OUT
echo "=== $NAME host=$(hostname) job=${SLURM_JOB_ID:-} restart=${SLURM_RESTART_COUNT:-0} gpu=${CUDA_VISIBLE_DEVICES:-none} ($(date)) steps=$STEPS lr=$LR seed=$SEED save=$SAVE_INT ==="
env | grep -E '^(DEVO_|MORPH_)' | sort > $MD/logs/devo_${NAME}_env.txt
FINAL=$OUT/model_step$(printf '%06d' $STEPS).pt
prune () {  # keep 2 newest of each family, never the final
  for fam in model_step model_0.9999_step opt; do
    ls -1 $OUT/${fam}*.pt 2>/dev/null | grep -E "/${fam}[0-9]+\.pt$" | sort | head -n -2 | grep -v "$FINAL" | xargs -r rm -f || true
  done
}
if [ ! -f "$FINAL" ] || [ ! -f "$OUT/opt$(printf '%06d' $STEPS).pt" -a ! -f "$OUT/.final_ok" ]; then
  ( while true; do sleep 60; prune; done ) & PR=$!
  python "$MORPH_PIPE/training/train_otv4_ar_hoct_atomic.py" --name "$NAME" --data morphogen1980_v3 --gene_size 1980 \
      --flow_matching true --source_cond_mode isolated --residual_target false \
      --delta_u_cond true --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
      --lambda_moment 1.0 --lr "$LR" --batch_size 256 \
      --steps "$STEPS" --save_interval "$SAVE_INT" --seed "$SEED"
  kill $PR || true
fi
[ -f "$FINAL" ] || { echo "ERROR: $FINAL not written" >&2; exit 1; }
python -c "import torch,sys; torch.load(sys.argv[1],map_location='cpu'); print('FINAL_LOADABLE', sys.argv[1])" "$FINAL"
touch $OUT/.final_ok
# keep only the scored non-EMA checkpoint
find $OUT -maxdepth 1 \( -name '*.pt' -o -name '*.pt.tmp' \) ! -name "$(basename $FINAL)" -delete
export DEVO_MORPH_PANEL=1980
for V in table cont soft; do
  RES=$MD/devo/results_${NAME}/$V
  if [ ! -f "$RES/morphogen_test_ctrl_adata.h5ad" ]; then
    mkdir -p "$RES"
    if [ $V = table ]; then export DEVO_GF_EMBED_PATH=$GF_TABLE; else export DEVO_GF_EMBED_PATH=$D/gf_$V.tsv; fi
    echo "--- eval $V gf=$DEVO_GF_EMBED_PATH"
    DEVO_MORPH_RESULTS="$RES" python "$MORPH_PIPE/inference/eval_fm_morphogen.py" --model_path "$FINAL" --tag "${NAME}_$V" \
        --out_dir "$RES" --panel 1980 --split v3
    echo "$DEVO_GF_EMBED_PATH" > $RES/gf_table_used.txt
  fi
  n=$(ls "$RES"/morphogen_test_{generated,true,ctrl}_adata.h5ad 2>/dev/null | wc -l)
  [ "$n" = 3 ] || { echo "ERROR: expected 3 adatas in $RES, found $n" >&2; exit 1; }
done
echo "=== MDO_DEVO_DONE case=$CASE arm=$ARM seed=$SEED ($(date)) ==="
