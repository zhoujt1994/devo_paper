#!/bin/bash
# Step 6 of methods/3_03_organoid_benchmark_comparison_methods.md: zero-shot STATE and CellFlow on the 20 held-out studies of the organoid five-fold benchmark.
# The models are those of the embryo benchmark (Figure 2), without any organoid training:
#   STATE     state_expr_nc_tgt_bal, seeds 42, 1, 2 (run folders state_expr_nc_tgt_bal, _s1, _s2), checkpoints/final.ckpt;
#             perturbation features of the data build state_expr_nc_tgt            -> tags f5stzs_s{42,1,2}
#   CellFlow  cellflow_gene_abl_aln_u_s{0,1,2}, save at 180,000 iterations          -> tags f5cfzs_s{0,1,2}
# One-step and rollout inference through inference/run_bl_loo_infer.sh (step 5 of methods/3_03_organoid_benchmark_comparison_methods.md).
#
# Inputs   the embryo checkpoints of the baselines group, under BL_MODELS
#          (default $DEVO_PAPER_WORK/baselines/checkpoints) and the STATE build under STATE_DATA_ROOT (default $DEVO_PAPER_WORK/baselines/state_data)
#          $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5_copy_<study>_*.npy  (step 2 of methods/3_03_organoid_benchmark_comparison_methods.md)
# Outputs  $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5{stzs,cfzs}_s<seed>_{1s,ro}_<study>_*.npy
# Resources used per model (20 studies, both modes): 1 GPU, 8 CPUs, 11 GB peak memory (64 GB requested), 3 min (STATE), 6 min (CellFlow).
#
#   bash inference/launch_f5_zs_bl.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; PY=${DEVO_PY:-python}
B=${BL_MODELS:-$DEVO_PAPER_WORK/baselines/checkpoints}      # checkpoint folder of pipeline/baselines
SD=${STATE_DATA_ROOT:-$DEVO_PAPER_WORK/baselines/state_data}   # STATE builds of pipeline/baselines
ALL=$($PY -c "import sys; sys.path.insert(0, '$G/modules'); import organoid_common as OC; print(' '.join(s for f in OC.ORGANOID_FOLDS.values() for s in f))" | tail -1)
[ $(echo $ALL | wc -w) -eq 20 ] || { echo "expected 20 studies"; exit 1; }
n=0
for S in 42 1 2; do
  SFX=$([ $S = 42 ] && echo "" || echo "_s$S"); M=$B/state_expr_nc_tgt_bal$SFX/run
  for f in $M/checkpoints/final.ckpt $SD/state_expr_nc_tgt/data/pert_features.pt; do [ -s $f ] || { echo "MISSING $f"; exit 1; }; done
  for LM in onestep rollout; do
    LOO_MODE=$LM METHOD=state TAG=f5stzs_s$S MD=$M CKPT=$M/checkpoints/final.ckpt PF=$SD/state_expr_nc_tgt/data/pert_features.pt STUDIES="$ALL" bash "$G/inference/run_bl_loo_infer.sh"
  done
  n=$((n+1))
done
for S in 0 1 2; do
  CK=$B/cellflow_gene_abl_aln_u_s$S/checkpoint/sweep/cf_gene_abl_aln_u_s${S}_it180000_CellFlow.pkl; [ -s $CK ] || { echo "MISSING $CK"; exit 1; }
  for LM in onestep rollout; do
    LOO_MODE=$LM METHOD=cf TAG=f5cfzs_s$S CKPT=$CK STUDIES="$ALL" bash "$G/inference/run_bl_loo_infer.sh"
  done
  n=$((n+1))
done
[ $n -eq 6 ] || { echo "ONLY $n OF 6"; exit 1; }
echo "F5ZS_DONE 6 zero-shot models"
