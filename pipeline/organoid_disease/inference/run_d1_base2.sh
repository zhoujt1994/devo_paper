#!/bin/bash
# Step 7 of methods/3_05_glioblastoma_organoids.md: Copy and Linear predictions for one glioblastoma patient (inference/gbm_organoid_baselines.py),
# one step, on the source cells that Devo receives. The linear fit uses the 15 healthy brain organoid studies that the
# organoid model was trained on (DEVO_BASELINE_FITSET=allstudy15), with the culture day as regressor.
#
#   PAT=gbm_8165C FIT=global bash inference/run_d1_base2.sh    # FIT = global | thr15 | tgt15 ; all three were run
#
# Inputs   organoid cache of the 15 studies (step 5 of methods/3_05_glioblastoma_organoids.md); test zarr of the patient (built on demand)
# Outputs  $DEVO_PAPER_WORK/organoid_disease/gbm/preds/pred_copy_<PAT>_d<src>_d<tgt>_unknown.npy
#          .../pred_dtlin{,thr15,tgt15}{ct,pop}_<PAT>_d<src>_d<tgt>_unknown.npy
# Resources used: 4 CPUs, 1.0 GB peak memory (128 GB requested), less than 1 minute.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
PAT=${PAT:?set PAT}; FIT=${FIT:?set FIT}
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"
PY=${DEVO_PY:-python}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
export ORG_PRED_DIR="$DEVO_PAPER_WORK/organoid_disease/gbm/preds"
export DEVO_NO_CLIP_GEN=1 DEVO_ORG_REAL_BASIS=all DEVO_SRC_MIN_CELLS=30
export DEVO_BASELINE_FITSET=allstudy15
unset DEVO_ZSCORE_STATS DEVO_LEGACY_FC_RATIO || true
PAIR=$($PY -c "
import sys; sys.path.insert(0,'$G/modules'); import organoid_common as OC
d=OC.ORGANOID_CONFIG['$PAT']['ot_days']; print(f'{d[0]}:{d[1]}')" | tail -1)
export DEVO_ORG_PAIRS_EXPLICIT="$PAIR"
$PY -u "$G/inference/gbm_organoid_baselines.py" --study "$PAT" --cond_mode unknown --fit "$FIT"
TAG=$([ "$FIT" = global ] && echo dtlin || echo "dtlin$FIT")
# check: the per-cell-type and the population emission exist and are not identical
$PY - "$PAT" "$TAG" "$PAIR" <<'PY'
import os, sys, numpy as np, hashlib
pat, tag, pair = sys.argv[1], sys.argv[2], sys.argv[3]
d0, d1 = pair.split(":")
pd_ = os.environ["ORG_PRED_DIR"]
fa = f"{pd_}/pred_{tag}ct_{pat}_d{d0}_d{d1}_unknown.npy"
fb = f"{pd_}/pred_{tag}pop_{pat}_d{d0}_d{d1}_unknown.npy"
for f in (fa, fb):
    assert os.path.exists(f), f"MISSING {f}"
A, B = np.load(fa), np.load(fb)
ha = hashlib.md5(A.tobytes()).hexdigest()[:12]; hb = hashlib.md5(B.tobytes()).hexdigest()[:12]
print(f"  {tag}ct md5={ha}  {tag}pop md5={hb}  identical={ha == hb}  maxdiff={np.abs(A-B).max():.4f}")
assert ha != hb, "the per-cell-type emission is identical to the population emission"
PY
echo "D1_BASE2_DONE $PAT $FIT $(date)"
