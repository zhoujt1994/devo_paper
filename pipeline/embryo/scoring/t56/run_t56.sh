#!/usr/bin/env bash
# Tasks 5 and 6, all passes (steps 1 to 3 of methods/2_15_celltype_transitions.md and step 1 of methods/2_18_score_cache_and_benchmark_figures.md): transition matrices and alignment scores, one-step and
# rollout, mouse and zebrafish; off-diagonal scores; copy of the one-step tables into the per-model store.
#
#   bash pipeline/embryo/scoring/t56/run_t56.sh
#
# Run after the scoring of Tasks 1 and 2 (one-step AND rollout): that step writes the cell type labels of the generated cells
# into ct_label_cache, and the rollout pass here only reads them.
# Inputs:  see compute_ct_transition.py; the model list comes from scoring/manifest.py (--ctmap_extra).
# Outputs: $DEVO_PAPER_WORK/embryo/scores/t56/ct_matrices{,_rollout}_{mouse,zebrafish}.npz,
#          ct_alignment{,_offdiag}{,_rollout}_{mouse,zebrafish}.csv
# Optional: CTMAP_ONLY="substr1,substr2" restricts the models to names that contain one of the substrings;
#           CTMAP_FORCE=1 recomputes rows that are already in the tables. Do not run two copies at the same time: every pass
#           reads its table, adds rows and writes it back.
# Resources used: 8 CPU and 128 GB requested, 14.1 GB peak, 18 minutes for the run that scored 6 new models together with the collect
# and report steps; a pass over 4 models x 4 runs from stored labels took 4 minutes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../env.sh"
S="$DEVO_PAPER_REPO/pipeline/embryo/scoring"
export DEVO_NO_CLIP_GEN=1                       # the score tables are computed on predictions that are not floored at 0
unset DEVO_ZSCORE_STATS DEVO_LEGACY_FC_RATIO DEVO_NO_COUNT_DETECT || true
ONLY=()
[ -n "${CTMAP_ONLY:-}" ] && ONLY=(--only "$CTMAP_ONLY")

EX5="$(python "$S/manifest.py" --ctmap_extra T5 "${ONLY[@]}")"
EX6="$(python "$S/manifest.py" --ctmap_extra T6 "${ONLY[@]}")"
CTMAP_EXTRA="$EX5" python "$S/t56/compute_ct_transition.py" mouse
CTMAP_EXTRA="$EX6" python "$S/t56/compute_ct_transition.py" zebrafish
# rollout: both variables are needed (CTMAP_GENSRC=1 alone would write into the one-step table), and the tags are the
# rollout tags
EX5R="$(python "$S/manifest.py" --ctmap_extra T5 --rollout "${ONLY[@]}")"
EX6R="$(python "$S/manifest.py" --ctmap_extra T6 --rollout "${ONLY[@]}")"
CTMAP_GENSRC=1 CTMAP_OUT_SUFFIX=_rollout CTMAP_EXTRA="$EX5R" python "$S/t56/compute_ct_transition.py" mouse
CTMAP_GENSRC=1 CTMAP_OUT_SUFFIX=_rollout CTMAP_EXTRA="$EX6R" python "$S/t56/compute_ct_transition.py" zebrafish
python "$S/t56/offdiag_ct_alignment.py"                           # both species, one-step
CTMAP_OUT_SUFFIX=_rollout python "$S/t56/offdiag_ct_alignment.py" # both species, rollout
# one-step tables -> per-model store -> tables (this also handles the tables of Tasks 3, 4 and 7 when they exist)
python "$S/t56/store_shared_tables.py" --split
python "$S/t56/store_shared_tables.py" --collect
echo T56_DONE
