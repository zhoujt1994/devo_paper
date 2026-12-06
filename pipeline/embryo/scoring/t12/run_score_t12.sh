#!/bin/bash
# Scores of Tasks 1 and 2, one-step and rollout, for every model and floor, and the combined tables
# (step 2 of methods/2_05_embryo_benchmark_inference.md and steps 3 to 5 of methods/2_06_expression_change_scores.md).
#
#   bash run_score_t12.sh                 # link, score everything, collect
#   STAGES="collect" bash run_score_t12.sh   # any subset of: link arms floors bulk collect
#
# Order of the original evaluation: the floors and baselines, then the bulk baselines, then the trained models (Devo, STATE,
# CellFlow), then the collection of the per-model store into the tables that the figures read.
#
# Generated expression is scored as written, without a floor at zero, and with the log2 fold change; in the original runs
# this was DEVO_NO_CLIP_GEN=1 with DEVO_ZSCORE_STATS and DEVO_LEGACY_FC_RATIO unset. These choices are fixed in
# analyze_comprehensive.py, so no variable has to be set here.
#
# Inputs:  $DEVO_PAPER_WORK/embryo/predictions/<run_name>/ (step 1 of methods/2_05_embryo_benchmark_inference.md), $DEVO_PAPER_WORK/baselines/predictions/<method>/
#          (pipeline/baselines/), the reference files of steps 1 and 2 of methods/2_06_expression_change_scores.md, the processed atlases.
# Outputs: $DEVO_PAPER_WORK/embryo/scores/store/<task>/<target>/<tag>.csv
#          $DEVO_PAPER_WORK/embryo/scores/t12/ev_{mouse,mouseroll,zebra,zebraroll}_<target>.csv
#
# resources used: CPU only; see score_arms.py (measured peak memory 9.4 GB for the largest stage pair).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../env.sh"
S="$DEVO_PAPER_REPO/pipeline/embryo/scoring"
T12="$DEVO_PAPER_WORK/embryo/scores/t12"
STAGES="${STAGES:-link arms floors bulk collect}"
has() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac }

MOUSE_PAIRS="E5.25:E4.5 E6.75:E6.5 E7.75:E7.5 E8.25:E8.0 E8.5a:E8.25 E13.5:E12.5"
ZEBRA_PAIRS="hpf4.8:hpf4.3 hpf7:hpf6 hpf8:hpf7 hpf11:hpf10 hpf12:hpf11"

# Floors and baselines that are scored as cells (prediction tags of pipeline/baselines/).
# Headline draws, scored for the one-step and for the rollout task. As in the original evaluation the same roster is given
# to both species; the scorer skips a tag that has no prediction for the stage (the tag traj_linear_adj_alltime has
# predictions for both species).
BASE_M="1nn_sc_ct_mouse,1nn_sc_pop_mouse,resamplectfulln2500_mouse,dataceil_mouse,traj_linear_adj_alltime_hoct,perctlin_adj_hoct,poplin_adj_hoct"
BASE_Z="1nn_sc_ct_zebrafish,1nn_sc_pop_zebrafish,resamplectfulln2500_zebrafish,dataceil_zebrafish,traj_linear_adj_alltime,perctlin_adj_zebra,poplin_adj_zebra"
BASE="$BASE_M,$BASE_Z"
# Copy floors and replicate draws of the sampling baselines, one-step only. These tags are scored with their own
# gates on the number of source cells:
#   NOGATE_*  stored rows without the columns n_real_src and n_gen_src   -> --min_real_src 1 --min_gen_src 0
#   NOREAL_*  stored rows without n_real_src and with n_gen_src          -> --min_real_src 1
# With the default gates (30 and 30) every value that remains is unchanged, and the change values of 9 (stage pair, cell
# type) entries with fewer than 30 real source cells become empty.
NOGATE_M="copyexact,copy_source_alltime_hoct,copy_source_alltime_hoct_r0,copy_source_alltime_hoct_r1,copy_source_alltime_hoct_r2"
NOGATE_M="$NOGATE_M,1nn_sc_ct_mouse_r0,1nn_sc_ct_mouse_r1,1nn_sc_ct_mouse_r2"
NOGATE_M="$NOGATE_M,traj_linear_adj_alltime_hoct_r0,traj_linear_adj_alltime_hoct_r1,traj_linear_adj_alltime_hoct_r2"
NOREAL_M="1nn_sc_pop_mouse_r0,1nn_sc_pop_mouse_r1,1nn_sc_pop_mouse_r2"
NOREAL_M="$NOREAL_M,dataceil_mouse_r0,dataceil_mouse_r1,dataceil_mouse_r2,resamplectfulln2500_mouse_r0,resamplectfulln2500_mouse_r1,resamplectfulln2500_mouse_r2"
NOGATE_Z="copyexact_zebra,1nn_sc_ct_zebrafish_r0,1nn_sc_ct_zebrafish_r1,1nn_sc_ct_zebrafish_r2"
NOGATE_Z="$NOGATE_Z,traj_linear_adj_alltime_r0,traj_linear_adj_alltime_r1"
NOREAL_Z="1nn_sc_pop_zebrafish_r0,1nn_sc_pop_zebrafish_r1,1nn_sc_pop_zebrafish_r2"
NOREAL_Z="$NOREAL_Z,dataceil_zebrafish_r0,dataceil_zebrafish_r1,dataceil_zebrafish_r2,resamplectfulln2500_zebrafish_r0,resamplectfulln2500_zebrafish_r1,resamplectfulln2500_zebrafish_r2"
# Copy floor of the rollout (the cells of the first stage carried to every later stage):
ROLL_M="copyroll_rollout"
ROLL_Z="copyroll_zebra_rollout"

if has link; then
  python "$S/link_predictions.py"
fi

if has floors; then
  python "$S/t12/score_arms.py" --task T1     --models "$BASE"
  python "$S/t12/score_arms.py" --task T1     --models "$NOREAL_M" --min_real_src 1
  python "$S/t12/score_arms.py" --task T1     --models "$NOGATE_M" --min_real_src 1 --min_gen_src 0
  python "$S/t12/score_arms.py" --task T1roll --models "$BASE,$ROLL_M"
  python "$S/t12/score_arms.py" --task T2     --models "$BASE"
  python "$S/t12/score_arms.py" --task T2     --models "$NOREAL_Z" --min_real_src 1
  python "$S/t12/score_arms.py" --task T2     --models "$NOGATE_Z" --min_real_src 1 --min_gen_src 0
  python "$S/t12/score_arms.py" --task T2roll --models "$BASE,$ROLL_Z"
fi

if has bulk; then
  # Bulk baselines (mean over the training stages, nearest condition): scored as profiles, not as cells.
  TMP=$(mktemp -d)
  for PR in $MOUSE_PAIRS; do
    for B in mean_bulk 1nn_bulk; do
      python "$S/t12/score_bulk_baselines.py" mouse ${B}_ct_hoct ${B}_pop_hoct ${B} "$PR" "$TMP/b.csv"
      python "$S/t12/scores_store.py" --task T1 --pair "${PR%%:*}" --split "$TMP/b.csv"
    done
  done
  for PR in $ZEBRA_PAIRS; do
    for B in mean_bulk 1nn_bulk; do
      python "$S/t12/score_bulk_baselines.py" zebrafish ${B}_ct_zebra ${B}_pop_zebra ${B}_zebra "$PR" "$TMP/b.csv"
      python "$S/t12/scores_store.py" --task T2 --pair "${PR%%:*}" --split "$TMP/b.csv"
    done
  done
  # Linear bulk baseline: per-gene line through the two nearest training stages (cell types) and the population line.
  for PR in $MOUSE_PAIRS; do
    python "$S/t12/score_bulk_baselines.py" mouse linbulk_ct_adj_hoct linbulk_pop_hoct linbulk "$PR" "$TMP/b.csv"
    python "$S/t12/scores_store.py" --task T1 --pair "${PR%%:*}" --split "$TMP/b.csv"
  done
  for PR in $ZEBRA_PAIRS; do
    python "$S/t12/score_bulk_baselines.py" zebrafish linbulk_ct_adj_zebra linbulk_pop_zebra linbulk_zebra "$PR" "$TMP/b.csv"
    python "$S/t12/scores_store.py" --task T2 --pair "${PR%%:*}" --split "$TMP/b.csv"
  done
  rm -rf "$TMP"
fi

if has arms; then
  for FAM in ${FAMILIES:-devo state cellflow}; do
    for TK in T1 T1roll T2 T2roll; do
      python "$S/t12/score_arms.py" --task $TK --family $FAM
    done
  done
fi

if has collect; then
  mkdir -p "$T12"
  for PR in $MOUSE_PAIRS; do T=${PR%%:*}
    python "$S/t12/scores_store.py" --task T1     --pair "$T" --collect "$T12/ev_mouse_${T}.csv"
    python "$S/t12/scores_store.py" --task T1roll --pair "$T" --collect "$T12/ev_mouseroll_${T}.csv"
  done
  for PR in $ZEBRA_PAIRS; do T=${PR%%:*}
    python "$S/t12/scores_store.py" --task T2     --pair "$T" --collect "$T12/ev_zebra_${T}.csv"
    python "$S/t12/scores_store.py" --task T2roll --pair "$T" --collect "$T12/ev_zebraroll_${T}.csv"
  done
fi
echo "SCORE_T12_DONE [$STAGES]"
