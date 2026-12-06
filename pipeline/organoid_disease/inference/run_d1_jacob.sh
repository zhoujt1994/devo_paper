#!/bin/bash
# Step 6 of methods/3_05_glioblastoma_organoids.md: Devo prediction for the glioblastoma organoids of Jacob et al. 2019. One call = one patient,
# all three training seeds. Each patient has two time points (week 2 and a late sample), so the prediction is one step:
# the real week-2 cells of the patient (2,500 cells drawn from all its cells) are moved to the late day.
#
#   PAT=gbm_8165C bash inference/run_d1_jacob.sh     # patients used: gbm_8165C, gbm_8165PV, gbm_8167 (gbm_8036 was also run)
#
# Inputs   $DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_symdrop_s<seed>_orgA_allstudy15/model_step040000.pt (step 4 of methods/3_05_glioblastoma_organoids.md)
#          processed disease atlas through modules/organoid_common.py (test zarr of the pair, built on demand)
# Outputs  $DEVO_PAPER_WORK/organoid_disease/gbm/preds/pred_d1_ast_<PAT>_s<seed>_1s_<PAT>_d<src>_d<tgt>_unknown.npy  (2,500 x 1,925)
# Resources used: 1 GPU, 8 CPUs requested, 6.2 GB peak memory (128 GB requested), 2 minutes per patient.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
PAT=${PAT:?set PAT, for example gbm_8165C}
ARM=symdrop
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"
PY=${DEVO_PY:-python}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
export ORG_PRED_DIR="$DEVO_PAPER_WORK/organoid_disease/gbm/preds"
export DEVO_NO_CLIP_GEN=1 DEVO_ORG_REAL_BASIS=all DEVO_SRC_MIN_CELLS=30
unset DEVO_ZSCORE_STATS DEVO_LEGACY_FC_RATIO || true

# The patients have no held-out days registered, so the (source, target) pair is taken from the two days of the patient
# and passed explicitly; without DEVO_ORG_PAIRS_EXPLICIT the list of pairs would be empty.
PAIR=$($PY -c "
import sys; sys.path.insert(0,'$G/modules')
import organoid_common as OC
d = OC.ORGANOID_CONFIG['$PAT']['ot_days']
assert len(d) == 2, f'expected 2 timepoints, got {d}'
print(f'{d[0]}:{d[1]}')" | tail -1)
[ -n "$PAIR" ] || { echo "COULD NOT DERIVE PAIR for $PAT"; exit 1; }
export DEVO_ORG_PAIRS_EXPLICIT="$PAIR"
echo "=== $PAT  pair=$PAIR"

SPECS=""
for SEED in 42 1 2; do
  CK="$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_${ARM}_s${SEED}_orgA_allstudy15/model_step040000.pt"
  [ -f "$CK" ] || { echo "NO_CKPT $CK"; exit 1; }
  SPECS="${SPECS}${SPECS:+,}d1_ast_${PAT}_s${SEED}_1s=${CK}"
done
$PY -u "$G/inference/organoid_infer_multi.py" --organ "$PAT" --cond_mode unknown --specs "$SPECS"

# check the output files
N=$(ls "$ORG_PRED_DIR"/pred_d1_ast_${PAT}_s*_1s_${PAT}_d${PAIR%%:*}_d${PAIR##*:}_unknown.npy 2>/dev/null | wc -l)
[ "$N" -eq 3 ] || { echo "INCOMPLETE: $N of 3 prediction files"; exit 1; }
echo "D1_JACOB_DONE $PAT $(date)"
