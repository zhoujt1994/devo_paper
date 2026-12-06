#!/bin/bash
# Training of the mouse cortex models (step 2 of methods/3_07_asd_developmental_delay.md and steps 3 and 5 of methods/3_08_asd_token_effect.md):
# fine-tune of the gene-space embryo model (run v2u_hoct_symdrop_s<SEED>, step 30,000) through the arm launcher
# train_organoid_arm.sh (ARM=symdrop), learning rate 1e-5, steps 30,000 -> 50,000.
#   VAR=wt       wild-type mouse cortex only: schwarz_time.zarr 1.0                              run v2u_schw2_wt_s<SEED>
#   VAR=xsp      schwarz_time.zarr 0.5 + human Autism pairs schwarz2_humanASD.zarr 0.5           run v2u_schw2_xsp_s<SEED>
#   VAR=xspSCZ | xspPTHS | xspSHAM   as xsp with the pairs of the control token (called by inference/run_xdis.sh)
# The mixtures are the data options schwarz2_<VAR> of the training script train_otv4_ar_organoid.py, which
# reads the zarrs from SCHWARZ_ZARR_DIR.
#   VAR=wt  SEED=42 SAVE=10000 bash training/run_schwarz2_train.sh        (seeds 42, 1, 2)
#   VAR=xsp SEED=42 SAVE=5000  bash training/run_schwarz2_train.sh
# Settings: pair sampler `full` with 25 % backward pairs; no module frozen (E14.5, P4 and P14 are new stage positions);
# cell-type holdout off, no ZINB loss, no source dropout on known labels; stage, disease and drug tables with the rows of
# this chain (data_prep/make_tokens.py, make_tokens_v2.py) through the override variables of the arm launcher.
# Output  $DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_<VAR>_s<SEED>/model_step050000.pt
# Resources used: 1 GPU, 8 CPUs, 18 GB (128 GB requested), 15 to 19 minutes.
#SBATCH --job-name=schw2_tr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
VAR=${VAR:?wt|xsp|xspSCZ|xspPTHS|xspSHAM}; SEED=${SEED:?set SEED}
ARM_LAUNCHER=$DEVO_PAPER_REPO/pipeline/organoid_disease/training/train_organoid_arm.sh
export CKPT_ROOT=${CKPT_ROOT:-$DEVO_PAPER_WORK/organoid_disease/checkpoints}
H=$DEVO_PAPER_WORK/organoid_disease/schwarz2026
export SCHWARZ_ZARR_DIR=$H/zarr
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
export DEVO_PAIR_SAMPLER=full DEVO_BACKWARD_FRAC=0.25
unset DEVO_TRAIN_ONLY DEVO_FREEZE_MODULES || true
export STAGE_U_OVERRIDE=$H/tables/stage_U_label_v2_alltime_schwarz.tsv
export STAGE_EMBED_OVERRIDE=$H/tables/GPT_embeddings_stage_alltime_schwarz.tsv
export DISEASE_EMBED_OVERRIDE=$H/tables/GPT_embeddings_disease_schwarz2.tsv
export DRUG_EMBED_OVERRIDE=$H/tables/GPT_embeddings_drug_schwarz2.tsv
for f in "$STAGE_U_OVERRIDE" "$STAGE_EMBED_OVERRIDE" "$DISEASE_EMBED_OVERRIDE" "$DRUG_EMBED_OVERRIDE"; do [ -s "$f" ] || { echo "MISSING TABLE $f"; exit 1; }; done
NAME=v2u_schw2_${VAR}_s${SEED}; BASE=$DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_s${SEED}/model_step030000.pt
[ -f "$BASE" ] || { echo "NO PRETRAIN CHECKPOINT $BASE"; exit 1; }
STEPS=50000                                             # 30,000 steps of the embryo model + 20,000 steps here
D=$CKPT_ROOT/$NAME; mkdir -p "$H/logs"; STDOUT=$H/logs/stdout_${NAME}.log
echo "=== $NAME data=schwarz2_$VAR steps->$STEPS ==="
set -o pipefail
env FT_BASE=$BASE FT_SEED_STEP=30000 LR=1e-5 ARM=symdrop SEED="$SEED" NAME="$NAME" DATA=schwarz2_$VAR STEPS="$STEPS" SAVE_INT=${SAVE:-10000} \
    HOLDOUT_CT=0 ZINB=0 SRC_DROP_KNOWN=0 \
    bash "$ARM_LAUNCHER" 2>&1 | tee -a "$STDOUT"
set +o pipefail
[ -f "$D/model_step0$(printf '%05d' $STEPS).pt" ] || { echo "NO FINAL CHECKPOINT in $D"; exit 1; }
grep -qm1 "\[data\] schwarz2_$VAR: mutants trained at" "$STDOUT" || { echo "WRONG DATA"; exit 1; }
echo "SCHW_TRAIN_DONE $NAME $(date)"
