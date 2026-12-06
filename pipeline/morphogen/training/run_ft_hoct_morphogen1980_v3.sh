#!/bin/bash
# Step 4 of methods/4a_02_morphogen_heldout_combinations.md: Devo trained from random initialization on the deployed split of the
# morphogen screen with the first launcher (runs `earlier_run_s42`, `earlier_run_s7`, `earlier_run_s13` of the tables).
#
# What it does: checks the condition table, then calls training/train_otv4_ar_hoct.py on the deployed training zarr.
# The original launcher had five arms (three pretrained starts, two learning rates) and a reduced-data option; the
# paper uses the arm `scratch` only, so this copy keeps that arm: random initialization, learning rate 1e-4.
# The stage dropout of the recipe (0.3 for the stage text, 0.3 for the stage vector) is set through the environment.
#
# Inputs:  $MORPH_DS/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr (step 6 of methods/4a_01_morphogen_panels_design_and_split.md), $MORPH_GF_TABLE (step 5 of methods/4a_01_morphogen_panels_design_and_split.md),
#          the stage tables $MORPH_STAGE_U and $MORPH_STAGE_EMBED, $MORPH_DS/GPT_embeddings_{species,drug,disease}.tsv.
# Outputs: $MORPH_R2/output_hoct_symdrop_morphogen1980_v3_scratch[_s<SEED>]/model_step<N>.pt
# Environment: SEED (42, 7, 13), STEPS (default 50000), SAVE_INT (default 5000), LR (default 1e-4).
#   The run of seed 42 used STEPS=50000 and its checkpoint of step 10000 is scored; the runs of seeds 7 and 13
#   used STEPS=10000. The learning rate schedule depends on STEPS, so seed 42 differs from seeds 7 and 13 in this.
# Resources used: 1 GPU, 24 CPUs, 96 GB; 21 min for 10,000 steps.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
REPO=$MORPH_R2
morph_cd "$REPO"
export DEVO_STAGE_U_PATH=$MORPH_STAGE_U
export DEVO_STAGE_EMBED_PATH=$MORPH_STAGE_EMBED
export DEVO_EXCLUDE_STAGES="embryonic day 8.55"
unset DEVO_ZSCORE_STATS || true
unset DEVO_NO_TEXT_EMBED || true
export DEVO_TRAIN_SPLIT_ONLY=1
export DEVO_P_STAGE_TEXT_DROP=0.3
export DEVO_P_STAGE_U_DROP=0.3
# The table of numeric dose features. Without this variable the data loader reads the text-embedding table
# `../datasets/GPT_embeddings_growth_factor.tsv`, which has the same shape and does not separate doses.
export DEVO_GF_EMBED_PATH=${DEVO_GF_EMBED_PATH:-$MORPH_GF_TABLE}
unset MORPH_ZARR MORPH_ANCHOR || true      # the default training zarr of train_otv4_ar_hoct.py (deployed split) is used
python "$MORPH_PIPE/lib/check_gf_table.py"

SEED=${SEED:-42}
SUF="_scratch"
if [ "$SEED" != "42" ]; then SUF="${SUF}_s${SEED}"; fi      # seed 42 has no seed suffix
NAME=hoct_symdrop_morphogen1980_v3${SUF}
OUT=output_${NAME}
mkdir -p "$OUT"
# The training script resumes from the newest model_step*.pt of the output folder. A run that was split into
# several jobs continues from the checkpoint of the previous job; RESUME_SCRATCH=0 refuses that.
_trained=$(ls -1 "$OUT"/model_step*.pt 2>/dev/null | grep -v 'model_step000000\.pt' | head -1 || true)
if [ -n "$_trained" ] && [ "${RESUME_SCRATCH:-1}" != "1" ]; then
  echo "ERROR: $OUT holds the trained checkpoint $_trained and RESUME_SCRATCH=0 was set." >&2
  exit 1
fi
if [ -n "$_trained" ]; then
  echo "scratch: continuing from $_trained"
fi
echo "=== $NAME  host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} ($(date)) ==="
echo "    arm=scratch  seed=$SEED  out=$OUT  lr=${LR:-1e-4}  steps=${STEPS:-50000}  drops: text=$DEVO_P_STAGE_TEXT_DROP u=$DEVO_P_STAGE_U_DROP"

python "$MORPH_PIPE/training/train_otv4_ar_hoct.py" --name "$NAME" --data morphogen1980_v3 --gene_size 1980 \
    --flow_matching true --source_cond_mode isolated --residual_target false \
    --delta_u_cond true --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
    --lambda_moment 1.0 --lr "${LR:-1e-4}" --batch_size 256 \
    --steps "${STEPS:-50000}" --save_interval "${SAVE_INT:-5000}" --seed "$SEED"
echo "=== done $NAME ($(date)) ==="
