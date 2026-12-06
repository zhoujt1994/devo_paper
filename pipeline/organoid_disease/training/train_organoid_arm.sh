#!/bin/bash
# Arm launcher of the organoid and disease models (called by run_ft_chain.sh and run_schwarz2_train.sh; step 2 of methods/3_02_organoid_benchmark_devo.md, step 4 of methods/3_05_glioblastoma_organoids.md, step 2 of methods/3_07_asd_developmental_delay.md and steps 3 and 5 of methods/3_08_asd_token_effect.md). It turns the variables of the caller into the environment of the Devo package and
# into the arguments of train_otv4_ar_organoid.py. It comes from the same original launcher as the embryo launcher
# (pipeline/embryo/training/train_arm.sh); only the arm of the models of this group (symdrop) is kept, together with the options
# that the callers use: other data option, warm start from a checkpoint, learning rate, number of steps, batch size, and the
# override of the stage, disease and drug tables.
#
# Variables (set by the caller)
#   ARM=symdrop  SEED  NAME=<run name>  DATA=<data option of train_otv4_ar_organoid.py>
#   LR (default 1e-4)  STEPS (default 30000)  SAVE_INT (default 7500)  BS (batch size; default of the training script: 512)
#   HOLDOUT_CT=1      target-side holdout of the three held-out mouse cell types (DEVO_HELDOUT_CT=1)
#   ZINB, SRC_DROP_KNOWN   passed as --lambda_zinb and --p_source_drop_known when set (the callers pass 0)
#   FT_BASE=<checkpoint>   warm start: the checkpoint is copied into the run folder as model_step<FT_SEED_STEP>.pt (with its EMA
#                          copy if present), so that the training script resumes from it and continues the step counter
#   STAGE_U_OVERRIDE, STAGE_EMBED_OVERRIDE, DISEASE_EMBED_OVERRIDE, DRUG_EMBED_OVERRIDE   tables with additional rows
#   CKPT_ROOT (default $DEVO_PAPER_WORK/organoid_disease/checkpoints)
# Other DEVO_* variables that the caller exports (DEVO_LATENT*, DEVO_DYNAMIC_MAXLEN, DEVO_PAIR_SAMPLER, DEVO_BACKWARD_FRAC,
# DEVO_ALLSTUDY_HOLDOUT, DEVO_STOP_STEP, ...) are read by the Devo package or by the training script.
#
# Output  $CKPT_ROOT/<NAME>/model_step<NNNNNN>.pt
# Needs   DEVO_PKG (checkout of the Devo package) and its Python environment active; 1 GPU.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
export PYTHONPATH="$DEVO_PKG:$HERE/../modules:$PYTHONPATH"
DS="${DEVO_DATASETS_DIR:-$DEVO_PAPER_WORK/embryo/datasets}"          # conditioning tables of the embryo pipeline
CKPT_ROOT="${CKPT_ROOT:-$DEVO_PAPER_WORK/organoid_disease/checkpoints}"

# Stage tables with the two stage labels of the all-time-point embryo zarr ("embryonic day 8.5", "embryonic day 8.55").
export DEVO_STAGE_U_PATH="$DS/stage_U_label_v2_alltime.tsv"
export DEVO_STAGE_EMBED_PATH="$DS/GPT_embeddings_stage_alltime.tsv"
# The package reads the other tables from ../datasets relative to the working directory; they are named here explicitly.
export DEVO_SPECIES_EMBED_PATH="$DS/GPT_embeddings_species.tsv"
export DEVO_GF_EMBED_PATH="$DS/GPT_embeddings_growth_factor.tsv"
export DEVO_DISEASE_EMBED_PATH="$DS/GPT_embeddings_disease.tsv"
export DEVO_DRUG_EMBED_PATH="$DS/GPT_embeddings_drug.tsv"
# Tables with additional rows (the stages and tokens of the mouse cortex models).
if [ -n "${STAGE_U_OVERRIDE:-}" ]; then export DEVO_STAGE_U_PATH="$STAGE_U_OVERRIDE"; fi
if [ -n "${STAGE_EMBED_OVERRIDE:-}" ]; then export DEVO_STAGE_EMBED_PATH="$STAGE_EMBED_OVERRIDE"; fi
if [ -n "${DISEASE_EMBED_OVERRIDE:-}" ]; then export DEVO_DISEASE_EMBED_PATH="$DISEASE_EMBED_OVERRIDE"; fi
if [ -n "${DRUG_EMBED_OVERRIDE:-}" ]; then export DEVO_DRUG_EMBED_PATH="$DRUG_EMBED_OVERRIDE"; fi
# Mouse E8.5b is excluded from training, as in the embryo models (it matters when the mix contains the mouse embryo data).
export DEVO_EXCLUDE_STAGES="embryonic day 8.55"

case "${ARM:-}" in
  symdrop) STAGE_TEXT_DROP=0.3; STAGE_U_DROP=0.3 ;;      # stage text and stage U each dropped with probability 0.3
  *)       echo "unknown ARM: ${ARM:-}" >&2; exit 2 ;;
esac
unset DEVO_ZSCORE_STATS                                   # log-normalised input
echo "    DEVO_ZSCORE_STATS=${DEVO_ZSCORE_STATS:-<unset, lognorm>}"
unset DEVO_NO_TEXT_EMBED DEVO_P_DELTA_U_DROP DEVO_NO_U_EMBED DEVO_HELDOUT_CT_AUDIT
export DEVO_TRAIN_SPLIT_ONLY=1                            # only frames with split == "train"
export DEVO_P_STAGE_TEXT_DROP="$STAGE_TEXT_DROP" DEVO_P_STAGE_U_DROP="$STAGE_U_DROP"
[ "${HOLDOUT_CT:-0}" = "1" ] && export DEVO_HELDOUT_CT=1 || unset DEVO_HELDOUT_CT
echo "    heldout_ct=${DEVO_HELDOUT_CT:-0} (target-side CT holdout)"
echo "    tables: stage=${DEVO_STAGE_EMBED_PATH##*/} u=${DEVO_STAGE_U_PATH##*/} disease=${DEVO_DISEASE_EMBED_PATH##*/} drug=${DEVO_DRUG_EMBED_PATH##*/}"
echo "    stage drops: text=${DEVO_P_STAGE_TEXT_DROP:-0} u=${DEVO_P_STAGE_U_DROP:-0}"
PSDK=""; [ -n "${SRC_DROP_KNOWN:-}" ] && PSDK="--p_source_drop_known $SRC_DROP_KNOWN"
ZARG=""; [ -n "${ZINB:-}" ] && ZARG="--lambda_zinb $ZINB"
BSARG=""; [ -n "${BS:-}" ] && BSARG="--batch_size $BS"
: "${NAME:=v2u_hoct_${ARM}_s${SEED:-42}}"
: "${DATA:?set DATA}"

# The training script writes to <working directory>/<run name>.
mkdir -p "$CKPT_ROOT"; cd "$CKPT_ROOT"

# Warm start: copy the base checkpoint into the run folder once; the training script then resumes from it.
if [ -n "${FT_BASE:-}" ]; then
  [ -f "$FT_BASE" ] || { echo "NO_FT_BASE $FT_BASE"; exit 1; }
  _OUT="$NAME"; mkdir -p "$_OUT"
  _SS="${FT_SEED_STEP:-0}"
  if [ "$_SS" = "0" ]; then _SEEDF="$_OUT/model.pt"
  else _SEEDF="$_OUT/model_step$(printf '%06d' "$_SS").pt"; fi
  if ls "$_OUT"/model_step*.pt >/dev/null 2>&1 || [ -f "$_OUT/model.pt" ]; then
    echo "    [ft] $_OUT already seeded / in progress -- auto-resuming, base NOT re-copied"
  else
    cp "$FT_BASE" "$_SEEDF"
    _EMA="$(dirname "$FT_BASE")/$(basename "$FT_BASE" | sed 's/^model_step/model_0.9999_step/')"
    [ -f "$_EMA" ] && cp "$_EMA" "$(echo "$_SEEDF" | sed 's/model\(_step\)\?/model_0.9999\1/')" || true
    echo "    [ft] seeded $_SEEDF from $FT_BASE (seed_step=$_SS)"
  fi
  echo "    [ft] DATA=$DATA LR=${LR:-1e-4} STEPS=${STEPS:-?} SAVE_INT=${SAVE_INT:-?}"
fi

echo "=== $NAME | ARM=$ARM SEED=${SEED:-42} STAGE_TEXT_DROP=$STAGE_TEXT_DROP STAGE_U_DROP=$STAGE_U_DROP SRC_DROP_KNOWN=${SRC_DROP_KNOWN:-0} DATA=$DATA ZINB=${ZINB:-0} ==="
python "$HERE/train_otv4_ar_organoid.py" --name "$NAME" --data "$DATA" \
  --flow_matching true \
  --source_cond_mode isolated --residual_target false \
  --delta_u_cond true --lr "${LR:-1e-4}" \
  --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
  --lambda_moment 1.0 \
  --steps "${STEPS:-30000}" --save_interval "${SAVE_INT:-7500}" --seed "${SEED:-42}" $BSARG $PSDK $ZARG
echo "DONE $NAME rc=$?"
