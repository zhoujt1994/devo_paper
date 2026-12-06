#!/bin/bash
# Step 4 of methods/3_05_glioblastoma_organoids.md: the organoid model of Figure 3C and 3D (run name v2u_hoct_symdrop_s<seed>_orgA_allstudy15).
# The gene-space embryo model (v2u_hoct_symdrop_s<seed>, step 30,000) is trained further on healthy brain organoids:
# 15 studies with within-study OT couplings (data option organoid_allstudy; the 17 brain studies minus brain_xia and
# brain_tru, which are kept aside) at a total weight of 0.80, plus the three embryo species at 0.20. The step counter
# continues from 30,000 to 40,000 with learning rate 1e-5 and batch size 128 (training/run_ft_chain.sh, stage A, fine-tune
# branch), which calls the arm launcher train_organoid_arm.sh with ARM=symdrop.
#
#   SEED=42 bash training/run_allstudy_train.sh      # seeds used: 42, 1, 2
#
# Inputs   $DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_s<seed>/model_step030000.pt
#          within-study OT zarrs $DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg/devo_organoid_<study>_ot_alltime_data.zarr
#          embryo training zarrs (human, mouse, zebrafish) of the embryo pipeline
# Output   $DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_symdrop_s<seed>_orgA_allstudy15/model_step040000.pt
# Resources used: 1 GPU (H100 80 GB), 8 CPUs requested, 79 GB peak memory (128 GB requested), 10 minutes for 10,000 steps.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
SEED=${SEED:-42}
ARM=symdrop
FT="$DEVO_PAPER_REPO/pipeline/organoid_disease/training/run_ft_chain.sh"
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
A_TAG="allstudy15"
# Pair sampler `full`: every ordered pair of frames of a trajectory can be drawn.
export DEVO_PAIR_SAMPLER=full
# Backward pairs: 25% of the sampled pairs are reversed (target earlier than source).
export DEVO_BACKWARD_FRAC=0.25
# The two smallest brain studies are kept out of training.
export DEVO_ALLSTUDY_HOLDOUT=brain_xia,brain_tru
LOGS="$DEVO_PAPER_WORK/organoid_disease/logs"; mkdir -p "$LOGS"
echo "=== organoid model (15 studies, within-study OT) seed=$SEED arm=$ARM tag=$A_TAG ==="
echo "    DEVO_PAIR_SAMPLER=$DEVO_PAIR_SAMPLER  DEVO_BACKWARD_FRAC=$DEVO_BACKWARD_FRAC"
# The lines that describe the training data (number of studies, studies kept aside, zarr paths) are printed by the
# data loader to standard output; they are kept in a file and checked below.
STDOUT_LOG=$LOGS/aststdout_s${SEED}.log
env ARM="$ARM" SEED="$SEED" STAGE=A A_TAG="$A_TAG" \
    STAGE_A_DATA="organoid_allstudy" STEPS_A=40000 SAVE_INT_A=500 bash "$FT" 2>&1 | tee "$STDOUT_LOG"
D="$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_${ARM}_s${SEED}_orgA_${A_TAG}"
[ -f "$D/model_step040000.pt" ] || { echo "NO FINAL CHECKPOINT in $D"; exit 1; }
# check that the training data were the within-study builds, 15 studies, with the two studies kept aside
grep -m1 'datasets_ksweep' "$STDOUT_LOG" > /dev/null || { echo "log has no ksweep path"; exit 1; }
grep -m1 'brain studies with per-study OT: 15' "$STDOUT_LOG" > /dev/null || { echo "not 15 training studies"; exit 1; }
grep -m1 "HELD OUT for checkpoint selection: \['brain_xia', 'brain_tru'\]" "$STDOUT_LOG" > /dev/null || { echo "studies were not kept aside"; exit 1; }
echo "ALLSTUDY_TRAIN_DONE seed=$SEED $(date)"
