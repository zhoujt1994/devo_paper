#!/bin/bash
# Fate attribution of the latent model at four branch points of the mouse embryo (Figure S6; steps 1 and 2 of methods/2_16_fate_attribution.md).
#
#   bash run_fate_attribution.sh ig        integrated gradients, 5 branches x 3 seeds (fate_ig.py, IG_N=600)
#   bash run_fate_attribution.sh perturb   perturbation check, 4 branches x 3 seeds (fate_perturb.py); needs `ig` of all seeds
#
# The checkpoint and the latent variables come from scoring/manifest.py (v2u_hoct_symdrop_latae200r5_s{42,1,2}); the two
# python scripts set every DEVO_* variable themselves (u only, stage tables of all stages).
# Branch icm3.5 is computed by `ig` as in the original run; it has no perturbation run and is not part of Figure S6.
#
# Inputs:  $DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_latae200r5_s{42,1,2}/model_step030000.pt
#          $DEVO_PAPER_WORK/embryo/zarr/devo_mouse_ot_alltime_data.zarr, $DEVO_PAPER_WORK/embryo/datasets/
# Outputs: $DEVO_PAPER_WORK/embryo/scores/s6/fate/<branch>/{genes,summary,ig}_s<seed>.* and perturb*_s<seed>.*
#
# resources used: ig      1 GPU, 8 CPUs, 160 GB requested (peak memory 44.6 GB), 10 min 20 s for the 15 runs and one other
#                         short run in the same job
#                 perturb 1 GPU, 8 CPUs, 128 GB requested (peak memory 31.8 GB), 11 min 26 s for the 12 runs
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
export PYTHONPATH="$DEVO_PKG${PYTHONPATH:+:$PYTHONPATH}"
HERE="$DEVO_PAPER_REPO/pipeline/embryo/inference"
OUT="$DEVO_PAPER_WORK/embryo/scores/s6/fate"
cd "$HERE"
case "${1:?ig or perturb}" in
  ig)
    for b in splM8.0 cle8.0 nc8.55 ps7.25 icm3.5; do for s in 42 1 2; do
      IG_N=600 python fate_ig.py $b $s
      [ -s "$OUT/$b/ig_s$s.npz" ] && [ -s "$OUT/$b/genes_s$s.csv" ] || { echo "FATAL: no output for $b seed $s"; exit 1; }
    done; done ;;
  perturb)
    for b in ps7.25 cle8.0 nc8.55 splM8.0; do for s in 42 1 2; do
      python fate_perturb.py $b $s
      [ -s "$OUT/$b/perturb_s$s.csv" ] || { echo "FATAL: no output for $b seed $s"; exit 1; }
    done; done ;;
  *) echo "FATAL: unknown step $1 (ig or perturb)"; exit 1 ;;
esac
echo "FATE_ATTRIBUTION_DONE $1"
