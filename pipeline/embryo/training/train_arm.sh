#!/bin/bash
# Train one run of the embryo roster (step 1 of methods/2_04_embryo_training.md).
#
#   bash pipeline/embryo/training/train_arm.sh <run_name>          e.g. v2u_hoct_symdrop_latae200r5_s42
#
# The run is looked up in pipeline/embryo/configs/runs.tsv (51 runs: 17 arms x seeds 42, 1, 2). The table gives the arm, the seed,
# the checkpoint interval, the audit flag and the extra environment variables of the run; the arm table below turns the arm into
# the arguments of train_otv4_ar.py and into the DEVO_* variables that the Devo package reads.
#
# Every run of the paper shares: flow matching, source conditioning "isolated", random frame pairs, Delta-u conditioning,
# moment loss weight 1.0, learning rate 1e-4, 30,000 steps, batch size 512, log-normalised input, training frames only
# (DEVO_TRAIN_SPLIT_ONLY=1), mouse E8.5b excluded, the three held-out mouse cell types removed on the target side
# (DEVO_HELDOUT_CT=1). An arm changes exactly the settings listed in its row of the arm table.
#
# Input   $DEVO_PAPER_WORK/embryo/zarr/ (step 2 of methods/2_02_embryo_ot_trajectories.md) or zarr_rawcount/ (step 5 of methods/2_03_embryo_conditions_and_training_data.md); $DEVO_PAPER_WORK/embryo/datasets/ tables
#         (steps 1 to 3 of methods/2_03_embryo_conditions_and_training_data.md); $DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz (step 6 of methods/2_03_embryo_conditions_and_training_data.md, latent runs only)
# Output  $DEVO_PAPER_WORK/embryo/checkpoints/<run_name>/model_step<NNNNNN>.pt ; the paper uses model_step030000.pt
# Needs   DEVO_PKG (checkout of the Devo package) and its Python environment active.
#
# Measured resources (one run): 1 GPU, 8 CPUs, 64 GB requested (48 GB for the ZINB runs); 1 h 09 min to 1 h 23 min wall time for
# the runs with a job record (latent runs and ZINB runs). Three runs ran out of GPU memory on a GPU with 20 GB and were repeated
# on a larger GPU with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (recorded in runs.tsv).
# With SLURM: sbatch --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=24:00:00 train_arm.sh <run_name>
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
RUN="${1:?usage: train_arm.sh <run_name>}"
RUNS="$HERE/../configs/runs.tsv"

ROW="$(awk -F'\t' -v r="$RUN" '$1 == r' "$RUNS")"
[ -n "$ROW" ] || { echo "run $RUN is not in $RUNS" >&2; exit 2; }
IFS=$'\t' read -r NAME ARM SEED SAVE_INT HOLDOUT_CT_AUDIT EXTRA_ENV _REST <<< "$ROW"

export PYTHONPATH="$DEVO_PKG:$PYTHONPATH"
DS="$DEVO_PAPER_WORK/embryo/datasets"
# Stage tables that also carry the two stage labels of the all-time-point zarr ("embryonic day 8.5", "embryonic day 8.55").
export DEVO_STAGE_U_PATH="$DS/stage_U_label_v2_alltime.tsv"
export DEVO_STAGE_EMBED_PATH="$DS/GPT_embeddings_stage_alltime.tsv"
# Mouse E8.5b is excluded from training (first stage of the second atlas, same age as E8.5a).
export DEVO_EXCLUDE_STAGES="embryonic day 8.55"

# Extra environment variables of the run (column extra_env; "-" = none; @WORK@ stands for $DEVO_PAPER_WORK).
if [ "$EXTRA_ENV" != "-" ]; then
  for kv in $EXTRA_ENV; do export "${kv//@WORK@/$DEVO_PAPER_WORK}"; done
fi

# Arm table. Unset variables keep the defaults of the command at the bottom.
case "$ARM" in
  symdrop|symdrop_latae200r5)
                  STAGE_TEXT_DROP=0.3; STAGE_U_DROP=0.3 ;;      # stage text and stage U each dropped with probability 0.3
  ctrl)           ;;                                             # no stage dropout
  notext)         NO_TEXT=1 ;;                                   # no stage text embedding
  nodu)           DELTA_U=false ;;                               # no Delta-u conditioning
  zinb_ctrl_fx)   DATA=otv4_alltime_rawcount; ZINB=0.1 ;;        # ZINB auxiliary loss on raw counts
  stage1h)        STAGE_1H=1 ;;                                  # stage text embedding replaced by a one-hot table
  species1h)      SPECIES_1H=1 ;;                                # species embedding replaced by a one-hot table
  gf1h)           GF_1H=1 ;;                                     # cell type embedding replaced by a one-hot table
  nou)            NO_U=1 ;;                                      # scalar U branch removed
  nomom)          MOMENT=0.0 ;;                                  # moment loss off
  legacy)         SCM=legacy ;;                                  # source conditioning "legacy"
  ssrep)          SCHED_SAMP=1; SS_REPREDICT=1 ;;                # scheduled sampling that re-predicts the source
  noot)           SHUFFLE=1 ;;                                   # targets permuted within the batch (no OT pairing)
  diff)           FM=false ;;                                    # noise-prediction diffusion in place of flow matching
  srcdropk)       SRC_DROP_KNOWN=0.5 ;;                          # source dropped for half of the rows with a known cell type
  sym_srcdropk)   STAGE_TEXT_DROP=0.3; STAGE_U_DROP=0.3; SRC_DROP_KNOWN=0.5 ;;
  *)              echo "unknown arm: $ARM" >&2; exit 2 ;;
esac

unset DEVO_ZSCORE_STATS                                           # log-normalised input in every run
echo "    DEVO_ZSCORE_STATS=${DEVO_ZSCORE_STATS:-<unset, lognorm>}"
[ "${NO_TEXT:-0}" = "1" ] && export DEVO_NO_TEXT_EMBED=1 || unset DEVO_NO_TEXT_EMBED
export DEVO_TRAIN_SPLIT_ONLY=1                                    # only frames with split == "train"
[ -n "${STAGE_TEXT_DROP:-}" ] && export DEVO_P_STAGE_TEXT_DROP="$STAGE_TEXT_DROP" || unset DEVO_P_STAGE_TEXT_DROP
[ -n "${STAGE_U_DROP:-}" ] && export DEVO_P_STAGE_U_DROP="$STAGE_U_DROP" || unset DEVO_P_STAGE_U_DROP
unset DEVO_P_DELTA_U_DROP
[ "${STAGE_1H:-0}" = "1" ]   && export DEVO_STAGE_EMBED_PATH="$DS/onehot_embeddings_stage.tsv"
[ "${SPECIES_1H:-0}" = "1" ] && export DEVO_SPECIES_EMBED_PATH="$DS/onehot_embeddings_species.tsv"
[ "${GF_1H:-0}" = "1" ]      && export DEVO_GF_EMBED_PATH="$DS/onehot_embeddings_growth_factor.tsv"
[ "${NO_U:-0}" = "1" ] && export DEVO_NO_U_EMBED=1 || unset DEVO_NO_U_EMBED
# Held-out cell types, target side only: the data loader removes pairs whose target is one of the three held-out mouse cell types.
export DEVO_HELDOUT_CT=1
[ "${HOLDOUT_CT_AUDIT:-0}" = "1" ] && export DEVO_HELDOUT_CT_AUDIT=1 || unset DEVO_HELDOUT_CT_AUDIT
echo "    heldout_ct=${DEVO_HELDOUT_CT:-0} (target-side CT holdout)"
_TB_S="${DEVO_STAGE_EMBED_PATH:-<GPT default>}"; _TB_P="${DEVO_SPECIES_EMBED_PATH:-<GPT default>}"
_TB_G="${DEVO_GF_EMBED_PATH:-<GPT default>}"
echo "    tables: stage=${_TB_S##*/} species=${_TB_P##*/} gf=${_TB_G##*/}"
echo "    stage drops: text=${DEVO_P_STAGE_TEXT_DROP:-0} u=${DEVO_P_STAGE_U_DROP:-0} delta_u=${DEVO_P_DELTA_U_DROP:-0} | NO_TEXT=${DEVO_NO_TEXT_EMBED:-0} NO_U=${DEVO_NO_U_EMBED:-0}"
SHARG=""; [ "${SHUFFLE:-0}" = "1" ] && SHARG="--shuffle_targets true"
SSARG=""; [ "${SCHED_SAMP:-0}" = "1" ] && SSARG="--scheduled_sampling true"
[ "${SS_REPREDICT:-0}" = "1" ] && SSARG="$SSARG --ss_repredict_source true"
PSDK=""; [ -n "${SRC_DROP_KNOWN:-}" ] && PSDK="--p_source_drop_known $SRC_DROP_KNOWN"
ZARG=""; [ -n "${ZINB:-}" ] && ZARG="--lambda_zinb $ZINB"

echo "=== $NAME | ARM=$ARM SEED=$SEED STAGE_TEXT_DROP=${STAGE_TEXT_DROP:-0} STAGE_U_DROP=${STAGE_U_DROP:-0} SRC_DROP_KNOWN=${SRC_DROP_KNOWN:-0} SAVE_INT=$SAVE_INT ==="

# The package reads the default GPT embedding tables from ../datasets relative to the working directory, and the training script
# writes to <working directory>/<run name>.
mkdir -p "$DEVO_PAPER_WORK/embryo/checkpoints"
cd "$DEVO_PAPER_WORK/embryo/checkpoints"
python "$HERE/train_otv4_ar.py" --name "$NAME" --data "${DATA:-otv4_alltime}" \
  --flow_matching "${FM:-true}" \
  --source_cond_mode "${SCM:-isolated}" --residual_target false \
  --delta_u_cond "${DELTA_U:-true}" --lr 1e-4 \
  --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
  --lambda_moment "${MOMENT:-1.0}" \
  --steps 30000 --save_interval "$SAVE_INT" --seed "$SEED" $PSDK $ZARG $SHARG $SSARG
echo "DONE $NAME rc=$?"
