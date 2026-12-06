#!/bin/bash
# Step 5 of methods/3_05_glioblastoma_organoids.md: per-(study, day) cache of real cells (modules/organoid_cache.py, basis `all`) for the units of
# the glioblastoma analysis: the 17 healthy brain organoid studies (the 15 training studies of the organoid model and
# the 2 studies kept aside) and the four glioblastoma patients of Jacob et al. 2019.
#
# Inputs   atlas files through modules/organoid_common.py (HNOCA atlas; processed disease atlas)
# Outputs  $DEVO_PAPER_WORK/organoid_disease/organoid_score_cache/<study>_d<day>_all_<hash>.npz
# Resources used per study: 1 job, at most 4.7 GB peak memory (brain_he), less than 1 minute.
# The studies of the five-fold benchmark are also built by data_prep/fold_bl_build_organoid_cache.sh; a day that exists
# is not rebuilt.
#
#   bash data_prep/gbm_build_organoid_cache.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"
PY=${DEVO_PY:-python}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
export DEVO_ORG_REAL_BASIS=all
STUDIES="brain_and brain_bha brain_bow brain_fio brain_fle brain_he brain_hua brain_kan brain_miu brain_pau brain_pel brain_sam brain_tre brain_tru brain_uzq brain_vel brain_xia gbm_8036 gbm_8165C gbm_8165PV gbm_8167"
for s in $STUDIES; do $PY -u "$G/modules/organoid_cache.py" --build --study "$s"; done
ok=0
for s in $STUDIES; do $PY "$G/modules/organoid_cache.py" --verify --study "$s" || ok=1; done
[ $ok = 0 ] && echo OCACHE_GBM_DONE || { echo OCACHE_GBM_MISSING; exit 1; }
