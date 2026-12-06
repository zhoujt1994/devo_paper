#!/bin/bash
# Step 1 of methods/3_03_organoid_benchmark_comparison_methods.md: build and verify the per-(study, day) cache of real cells (modules/organoid_cache.py)
# for the 24 studies of the five-fold benchmark (20 fold studies and 4 train-only studies), basis `all`
# (every real cell of the day).
#
# Inputs   the organoid atlas files, through modules/organoid_common.py
# Outputs  $DEVO_PAPER_WORK/organoid_disease/organoid_score_cache/<study>_d<day>_all_<hash>.npz
# Resources used: 8 CPUs, 57 GB peak memory (96 GB requested), 8 minutes for all 24 studies.
#
#   bash data_prep/fold_bl_build_organoid_cache.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"
PY=${DEVO_PY:-python}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
export DEVO_ORG_REAL_BASIS=all
STUDIES=$($PY -c "import sys; sys.path.insert(0, '$G/modules'); import organoid_common as OC; print(' '.join([s for f in OC.ORGANOID_FOLDS.values() for s in f] + list(OC.ORGANOID_FOLD_TRAIN_ONLY)))" | tail -1)
[ "$(echo $STUDIES | wc -w)" -eq 24 ] || { echo "expected 24 studies, got: $STUDIES"; exit 1; }
for s in $STUDIES; do $PY -u "$G/modules/organoid_cache.py" --build --study "$s"; done
ok=0
for s in $STUDIES; do $PY "$G/modules/organoid_cache.py" --verify --study "$s" || ok=1; done
[ $ok = 0 ] && echo OCACHE_FOLD_DONE || { echo OCACHE_FOLD_MISSING; exit 1; }
