#!/bin/bash
# Step 1 of methods/2_09_baselines_cellflow.md: train the nine CellFlow benchmark models,
# {gene, pca, vae} x seeds {0, 1, 2}, 300,000 iterations each, checkpoints every 60,000 iterations.
# What it does: calls run_cf_ablate.sh once per (space, seed) with the settings of the benchmark:
#   CF_ABL=aln_u_s<seed>, CF_SEED=<seed>, CF_TRAIN_SEED=<seed>, BASE_SHARED_U=1 (cross-species coordinate U as the time
#   condition, the coordinate that Devo is conditioned on), BASE_SRC_COND=0, CF_TUTORIAL_ARCH=0, CF_TOTAL=300000,
#   CF_SWEEP_EVERY=60000.
# CF_SEED alone changes only the parameter initialisation; CF_TRAIN_SEED (local patch of CellFlow,
# configs/cellflow_local_patch.diff) also changes the batch order and the step noise.
#
#   SPACES, SEEDS   narrow the grid (defaults: "gene pca vae", "0 1 2")
#   ARMS            "u" (default, the benchmark) or "u cond"; cond adds source time and time difference (BASE_SRC_COND=1)
#                   and is not used in the paper
#   SUBMIT          command put in front of each run; empty (default) = run one after the other with bash, e.g.
#                   SUBMIT="srun --gres=gpu:1 -c 12 --mem=200G -t 8:00:00"
# Inputs / outputs / resources: see run_cf_ablate.sh. The paper uses the checkpoint at 180,000 iterations of each run.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for SPACE in ${SPACES:-gene pca vae}; do
  for ARM in ${ARMS:-u}; do
    for SEED in ${SEEDS:-0 1 2}; do
      SRC=$( [ "$ARM" = cond ] && echo 1 || echo 0 )
      echo "  ${SPACE}/${ARM}/seed${SEED}  shared_u=1 src=${SRC}"
      CF_SPACE="$SPACE" CF_ABL="aln_${ARM}_s${SEED}" CF_SEED="$SEED" BASE_SHARED_U=1 BASE_SRC_COND="$SRC" \
        CF_TUTORIAL_ARCH=0 CF_TOTAL=300000 CF_SWEEP_EVERY=60000 CF_TRAIN_SEED="$SEED" \
        ${SUBMIT:-} bash "$HERE/run_cf_ablate.sh"
    done
  done
done
