#!/bin/bash
# Step 4 of methods/4a_02_morphogen_heldout_combinations.md: inference of the Devo runs of the first launcher on the deployed test zarr.
#
# What it does: checks the condition table, then calls inference/eval_fm_morphogen.py on one checkpoint. It writes
# three row-aligned files (generated, true, control); `condition` is the cocktail and `real_cell_type` is the plate.
# The condition table and the stage tables must be those of training. This launcher runs the arm `scratch`.
# The sampler is not seeded (DEVO_EVAL_SEED=none is set here): a new run gives another draw of the generated cells.
#
# Inputs:  $MORPH_R2/output_hoct_symdrop_morphogen1980_v3_scratch[_s<SEED>]/model_step<STEP>.pt (step 4 of methods/4a_02_morphogen_heldout_combinations.md),
#          the deployed test and training zarr (step 6 of methods/4a_01_morphogen_panels_design_and_split.md), $MORPH_GF_TABLE, the stage tables.
# Outputs: $MORPH_R2/results_hoct_morph1980_v3_scratch[_s<SEED>]/step<STEP>/morphogen_test_{generated,true,ctrl}_adata.h5ad
# Environment: SEED (42, 7, 13), STEP (the paper uses 010000; default: the newest checkpoint), EMA=1 (not used), FORCE=1.
# Resources used: 1 GPU; about 5 min.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
REPO=$MORPH_R2
morph_cd "$REPO"
export DEVO_STAGE_U_PATH=$MORPH_STAGE_U
export DEVO_STAGE_EMBED_PATH=$MORPH_STAGE_EMBED
export DEVO_EXCLUDE_STAGES="embryonic day 8.55"
unset DEVO_ZSCORE_STATS || true
unset DEVO_NO_TEXT_EMBED || true
export DEVO_GF_EMBED_PATH=${DEVO_GF_EMBED_PATH:-$MORPH_GF_TABLE}
export DEVO_MORPH_PANEL=1980
export MORPH_TEST_ZARR=$MORPH_DS/devo_testsets/morphogen_test_sets2_panel1980_v3.zarr
export MORPH_TRAIN_ZARR=$MORPH_DS/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr
export DEVO_EVAL_SEED=none

# SEED must be the seed of the training run: the suffix rule is that of training/run_ft_hoct_morphogen1980_v3.sh.
SEED=${SEED:-42}
SUF="_scratch"
if [ "$SEED" != "42" ]; then SUF="${SUF}_s${SEED}"; fi
TRAINDIR=output_hoct_symdrop_morphogen1980_v3${SUF}
PREFIX=$([ "${EMA:-0}" = "1" ] && echo "model_0.9999_step" || echo "model_step")
if [ -n "${STEP:-}" ]; then
  CKPT="$TRAINDIR/${PREFIX}${STEP}.pt"
else
  CKPT=$(ls -1 "$TRAINDIR"/${PREFIX}*.pt 2>/dev/null | sort | tail -1)
fi
[ -n "$CKPT" ] && [ -f "$CKPT" ] || { echo "ERROR: no checkpoint at $CKPT" >&2; exit 1; }
# One output folder per checkpoint. The step is read from the file name.
CKPT_STEP=$(basename "$CKPT" | sed -E 's/.*step0*([0-9]+)\.pt/\1/')
OUTDIR=results_hoct_morph1980_v3${SUF}/step$(printf '%06d' "$CKPT_STEP")${EMA:+_ema}
if [ -f "$OUTDIR/morphogen_test_generated_adata.h5ad" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "already done: $OUTDIR  (FORCE=1 to redo)"; exit 0
fi

python "$MORPH_PIPE/lib/check_gf_table.py"
mkdir -p "$OUTDIR"
export DEVO_MORPH_RESULTS="$OUTDIR"
echo "=== eval arm=scratch ckpt=$CKPT out=$OUTDIR host=$(hostname) ($(date)) ==="
python "$MORPH_PIPE/inference/eval_fm_morphogen.py" --model_path "$CKPT" --tag "hoct1980v3_scratch" \
       --out_dir "$OUTDIR" --panel 1980 --split v3
echo "=== done scratch ($(date)) ==="
