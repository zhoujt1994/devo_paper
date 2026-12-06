#!/bin/bash
# Step 7 of methods/2_10_baselines_state.md: chained rollout of one STATE arm (generated cells are the next source).
# What it does: sets the environment of the arm and calls rollout_baseline.py, which imports predict() of
#               state_aligned_infer.py (STATE_NO_RUN=1) and walks every stage of the species.
#
# Environment:
#   MODEL_NAME   arm name = output name (e.g. state_se_nc_tgt_s2)                                  REQUIRED
#   STATE_DATA   build name under <state_data>/ that the arm was trained on (pert_features.pt)     REQUIRED
#   EMBED_KEY    X_hvg (default, STATE-expr) | X_se (STATE-embed)
#   SPECIES      mouse (default) | zebrafish
#   STATE_MD     run folder, default work/baselines/checkpoints/<MODEL_NAME>/run
#   STATE_CKPT   checkpoint, default <STATE_MD>/checkpoints/final.ckpt
# The benchmark rollouts used BASE_SHARED_U=1, BASE_SRC_COND=0, final.ckpt, and for STATE-embed the default
# SE_INPROC=0 (each step calls `state emb transform` in a subprocess, batch size 128).
# Inputs:  the run folder (step 5), <state_data>/<STATE_DATA>/data/pert_features.pt, work/embryo/scores/ref/test_zarrs_rollout/,
#          for X_se the SE-600M folder
# Outputs: work/baselines/predictions/state/pred_<MODEL_NAME>_rollout_<stage>_unknown.npy (mouse, 18 files),
#          pred_<MODEL_NAME>_zebra_rollout_<stage>_unknown.npy (zebrafish, 14 files)
# Resources of the original runs: 1 GPU, 8 CPUs, 200 GB requested (64 GB in the batched launcher), 4 h limit.
#   STATE-expr: 20 s to 1 min 37 s per (arm, species). STATE-embed: about 1 h per (arm, species), because the
#   SE-600M encoder is loaded again at each of the 18 steps.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../data_prep/state_env.sh"
: "${MODEL_NAME:?set MODEL_NAME=<arm name>}"
# the arm's OWN conditioning -- the rollout chain conditions each step, so a mismatch here is the
# same silent-drift failure the per-step inference had
export BASE_SHARED_U=1 BASE_SRC_COND=${BASE_SRC_COND:-0}
export STATE_PERT_FEATURES="$SD/${STATE_DATA:?}/data/pert_features.pt"
# FINAL, not last/best: matching Devo's final step and CellFlow's final iterate.
# STATE_MD is the seeded run dir (pert_onehot_map.pt is per-seed) while STATE_DATA stays the
# seedless build (all seeds share one pert_features.pt).
export STATE_MD="${STATE_MD:-$BL_CKPT/$MODEL_NAME/run}"
export STATE_CKPT="${STATE_CKPT:-$STATE_MD/checkpoints/final.ckpt}"
[ -s "$STATE_CKPT" ] || { echo "FATAL: no checkpoint at $STATE_CKPT"; exit 1; }
export EMBED_KEY=${EMBED_KEY:-X_hvg}
if [ "$EMBED_KEY" = "X_hvg" ]; then export STATE_USE_LATENT=1 STATE_SE_INPUT=0
else export STATE_USE_LATENT=0 STATE_SE_INPUT=1; fi
export STATE_SE600M="$SE"
echo "=== rollout $MODEL_NAME | data=$STATE_DATA embed=$EMBED_KEY src_cond=$BASE_SRC_COND species=${SPECIES:-mouse} ckpt=$(basename $STATE_CKPT) ==="
$ST_PY "${ROLLOUT_PY:-$HERE/rollout_baseline.py}" "$MODEL_NAME" "${SPECIES:-mouse}"
echo "STATE_ROLLOUT_DONE $MODEL_NAME ${SPECIES:-mouse}"
