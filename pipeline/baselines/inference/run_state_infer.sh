#!/bin/bash
# Step 6 of methods/2_10_baselines_state.md (one-step predictions: mouse, zebrafish, and Tasks 3 and 4).
# What it does: one-step STATE inference of one arm through state_aligned_infer.py.
#
# NEVER `state tx infer`. That command returns its input here: an inference h5ad labels every cell
# `to_<target>`, so the command finds zero control cells, prints "leaving rows unchanged", and
# writes out a COPY OF THE INPUT (|pred - input| = 0, and two checkpoints 32,000 steps apart gave
# byte-identical output). It also draws RANDOM basal cells, which breaks Tasks 5 and 6, where the
# source cell type of row i of the test zarr is paired with prediction row i.
# state_aligned_infer.py supplies control cells AND preserves the row correspondence.
#
# Environment:
#   STATE_PRED_TAG   arm name = output name (e.g. state_expr_nc_tgt_bal_s1)            REQUIRED
#   EMBED_KEY        X_hvg (STATE-expr) | X_se (STATE-embed)                           REQUIRED
#   STATE_DATA       build name under <state_data>/ that the arm was trained on        REQUIRED
#                    (state_expr_nc_tgt | state_se_nc_tgt; all seeds of an arm share one pert_features.pt)
#   KIND             mouse | zebra | e125 (e125 = Tasks 3 and 4, from the 12,000 E12.5 seed cells)   REQUIRED
#   STATE_MD         run folder, default work/baselines/checkpoints/<STATE_PRED_TAG>/run
#   STATE_CKPT       checkpoint, default <STATE_MD>/checkpoints/final.ckpt (the benchmark predictions used final.ckpt,
#                    the last iterate of the 48,000-step run)
# Inputs:  the run folder (step 5), <state_data>/<STATE_DATA>/data/pert_features.pt (step 3), work/embryo/scores/ref/test_zarrs/,
#          work/embryo/scores/t34/seed_t34_e125_exact.npz; for X_se also <state_data>/se_eval/ (step 4)
# Outputs: work/baselines/predictions/state/pred_<tag>_<target>_unknown.npy, pred_<tag>_zebra_<target>_unknown.npy,
#          work/baselines/predictions/state/t34/pred_<tag>_tde125_E13.5_unknown.npy
# Resources of the original runs: 1 GPU, 8 CPUs; 96 GB requested for mouse / zebrafish (20 s to 3 min per job),
#          200 GB requested for Tasks 3 and 4 of the STATE-embed arms.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../data_prep/state_env.sh"

: "${STATE_PRED_TAG:?set STATE_PRED_TAG=<arm name>}"
: "${EMBED_KEY:?}"
: "${STATE_DATA:?set STATE_DATA=<build name the arm was trained on>}"
export STATE_MD="${STATE_MD:-$BL_CKPT/$STATE_PRED_TAG/run}"
export STATE_CKPT="${STATE_CKPT:-$STATE_MD/checkpoints/final.ckpt}"
[ -s "$STATE_CKPT" ] || { echo "FATAL checkpoint missing: $STATE_CKPT"; exit 1; }

# Which output tensor to read is a property of the CONFIGURATION, and getting it wrong is silent:
#   X_hvg + gene -> the latent IS gene space and the gene_decoder is NOT trained -> read `preds`
#                   (STATE_USE_LATENT=1). Reading the decoder gave profile pearson 0.007 vs 0.9905.
#   X_se  + gene -> store_raw_expression is set, the decoder IS trained -> read the decoded output.
if [ "$EMBED_KEY" = "X_hvg" ]; then
  export STATE_USE_LATENT=1; export STATE_SE_INPUT=0
else
  export STATE_USE_LATENT=0; export STATE_SE_INPUT=1   # input is 2058-dim X_se from se_eval/
fi

case "${KIND:?}" in
  mouse) SPECIES=mouse ;;
  zebra) SPECIES=zebrafish ;;
  # e125 is NOT "mouse": Tasks 3 and 4 are generated from the balanced 12k E12.5 SEED, not the test zarr.
  # state_aligned_infer.py selects that with the literal argv "t3b".
  e125)  SPECIES=t3b ;;
  *) echo "FATAL unknown KIND=$KIND"; exit 1 ;;
esac
echo "=== STATE infer | $STATE_PRED_TAG | $EMBED_KEY | KIND=$KIND -> $SPECIES ==="
echo "    ckpt=$STATE_CKPT"
echo "    USE_LATENT=$STATE_USE_LATENT SE_INPUT=$STATE_SE_INPUT"
# The features the arm trained with.
export STATE_PERT_FEATURES="$SD/${STATE_DATA}/data/pert_features.pt"
$ST_PY "$HERE/state_aligned_infer.py" "$SPECIES"
echo "STATE_INFER_DONE $STATE_PRED_TAG $KIND"
