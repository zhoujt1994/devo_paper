#!/bin/bash
# Launcher of the non-learned comparison rows of Tasks 1, 2, 5, 6 and of the rollout
# (step 1 of methods/2_07_baselines_copy_resample_1nn.md; the rows are described there and in methods/2_08_baselines_linear.md): runs every generator of these rows, both species, in order.
#
#   bash pipeline/baselines/inference/make_baselines.sh [mouse|zebrafish|both]      default: both
#
# What each row is (tags in brackets; files are work/baselines/predictions/<method>/pred_<tag>_<target>_unknown.npy):
#   Copy                    the exact source cells of the test zarr [copyexact, copyexact_zebra]; for the rollout,
#                           the start cells of the chain carried forward [copyroll]
#   Resample                per-cell-type half: source cells re-drawn to the composition of the target
#                           [resamplectfulln2500_<sp>]; population half: 2,500 cells of the source stage drawn
#                           with replacement [copy_source_alltime_hoct (mouse), copy_source (zebrafish)]
#   Data ceiling            2,500 real cells of the target stage [dataceil_<sp>]
#   Mean (bulk), 1-NN (bulk)  [mean_bulk_{ct,pop}, 1nn_bulk_{ct,pop}; suffix _hoct (mouse) or _zebra]
#   1-NN (cell retrieval)   [1nn_sc_ct_<sp> per cell type, 1nn_sc_pop_<sp> population]
#   Linear sc               one line per sampled trajectory of the training zarr
#                           [traj_linear_adj_alltime_hoct (mouse), traj_linear_adj_alltime (zebrafish)]
#   Linear bulk             lines fitted on real pseudobulk [linbulk_{ct_adj,pop}: the profiles;
#                           perctlin_adj / poplin_adj: the fit applied to the source cells]
# Replicate draws: the rows with a random draw get the first draw (seed 0) and the draws r0, r1, r2
# (seeds 1000, 1001, 1002); the table of the paper averages the first draw, r0 and r1.
#
# Cell-type holdout: the three held-out cell types (first heart field, forebrain/midbrain, hindbrain) are
# a mouse vocabulary. Every generator applies the holdout to mouse only and by default (DEVO_HELDOUT_CT=1).
#
# Inputs: the training zarr, the processed atlas, the test zarrs and the text embedding of the cell-type
# names, at the locations of lib/paths.sh. Environment: the python environment of the Devo package
# (numpy, pandas, anndata, zarr). Resources measured: 1 CPU, peak memory 23 GB (mouse) and 9 GB (zebrafish), about 15 minutes for both species.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
G="$BL_HOME/inference"
WHICH=${1:-both}

run_species () {
  local SP=$1
  echo "=== baselines: $SP ==="
  python "$G/gen_copy_exact.py" "$SP"                    # copyexact[_zebra]
  python "$G/gen_copy_rollout.py" "$SP"                  # copyroll
  python "$G/compute_mean_knn_baselines.py" "$SP"                   # 1nn_sc_pop_<sp>, first draw (holdout on for mouse)
  for R in r0 r1 r2; do
    # The replicate draws of the population half are generated WITHOUT the cell-type holdout
    # (DEVO_HELDOUT_CT=0), and the first draw with DEVO_HELDOUT_CT=1. For mouse the pools of r0, r1, r2
    # therefore contain the three held-out cell types. Zebrafish has no holdout, so the flag has no effect there.
    DEVO_HELDOUT_CT=0 DEVO_REP=$R python "$G/compute_mean_knn_baselines.py" "$SP"   # 1nn_sc_pop_<sp>_r<k>
  done
  for R in "" r0 r1 r2; do
    DEVO_REP=$R python "$G/gen_resample_perct.py" "$SP"             # resamplectfulln2500_<sp>[_r<k>]
  done
  python "$G/gen_1nn_t1t2.py" "$SP"                      # 1nn_sc_ct_<sp> and r0, r1, r2
  python "$G/gen_data_ceiling.py" "$SP"                  # dataceil_<sp> and r0, r1, r2
  python "$G/build_bulk_mean_1nn.py" "$SP"               # mean_bulk_*, 1nn_bulk_*
  python "$G/build_perct_linear.py" "$SP"                # linbulk_*, perctlin_*, poplin_adj
  if [ "$SP" = "mouse" ]; then
    python "$G/compute_linear_baselines_otv4.py"         # copy_source_alltime_hoct (+ r0, r1, r2), traj_linear_*_alltime_hoct
    python "$G/gen_linear_sc_replicates.py"              # traj_linear_adj_alltime_hoct_r0, r1, r2
  else
    LINBASE_SPECIES=$SP LINBASE_TAG=alltime python "$G/compute_linear_baselines_xspecies.py"   # copy_source_alltime, traj_linear_*_alltime
    LINBASE_SPECIES=$SP LINBASE_TAG=alltime python "$G/gen_linear_sc_replicates.py"            # traj_linear_adj_alltime_r0, r1, r2
    # The table reads the zebrafish whole-stage resample under the tag `copy_source` (no suffix). That draw
    # depends only on the atlas of the source stage and on the seed, not on the zarr, so the file with the
    # tag `copy_source_alltime` is the same array; it is linked under the name that the table reads.
    for f in "$BL_PRED"/resample/pred_copy_source_alltime_hpf*_unknown.npy; do
      ln -sfn "$(basename "$f")" "${f/copy_source_alltime_/copy_source_}"
    done
  fi
  # The rollout scorer of Tasks 1 and 2 looks for the tag `<tag>_rollout` (mouse) or `<tag>_zebra_rollout`
  # (zebrafish); the copy floor of the rollout is the same file under that name.
  local RT=copyroll_rollout PFX=E; [ "$SP" = "zebrafish" ] && { RT=copyroll_zebra_rollout; PFX=hpf; }
  for f in "$BL_PRED"/copy/pred_copyroll_${PFX}*_unknown.npy; do
    ln -sfn "$(basename "$f")" "${f/pred_copyroll_/pred_${RT}_}"
  done
}

case "$WHICH" in
  mouse|zebrafish) run_species "$WHICH" ;;
  both) run_species mouse; run_species zebrafish ;;
  *) echo "usage: make_baselines.sh [mouse|zebrafish|both]"; exit 1 ;;
esac
echo "MAKE_BASELINES_DONE"
