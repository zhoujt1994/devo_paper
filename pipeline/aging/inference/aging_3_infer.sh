#!/bin/bash
# Steps 2 to 4 of methods/5_02_aging_training_rollout_pairing_rule.md: age genes, rollouts, and the scores of the rollouts.
# A rollout starts from every cell of a real section and steps through the consecutive ages of its batch (each prediction is
# the next source; the 48-neighbour microenvironment is computed again from the generated cells). The linear regression (ridge on
# [source, neighbour mean, age gap, age gap x cell type]) is rolled out the same way.
# Usage : bash aging_3_infer.sh [ARMS] [GPU]     (ARMS as in aging_2_train.sh; the paper uses all six arms)
# Input : $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/ (step 5 of methods/5_01_*.md), $DEVO_PAPER_WORK/aging/aging_h5ct_latent_<arm>/model_0.9999.pt
# Output: $DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/{age_gene_ranking.csv, lr_preds.pkl, <run>/niche_means.pkl,
#         <run>/rollout_dump.pkl, aging_gene_groups.csv, aging_gene_summary.csv}
# Resources: 1 GPU; memory and run time were not recorded.
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package (branch spatial_release)}"
PY=${PY:-python}; W=$DEVO_PAPER_WORK/aging; S=$HERE/../scoring; mkdir -p "$W/logs"; cd "$W"
ARMS=(${1:-sp_ot50 nosp_ot50}); GPU=${2:-0}; OUT=results/aging_rollout_h5ct; mkdir -p $OUT
export NUMPY_MADVISE_HUGEPAGE=0
export DEVO_LU_LABEL=celltype DEVO_RO_ROOT=$W/datasets/aging_h5ct_fwd DEVO_RO_LR_CACHE=$OUT/lr_preds.pkl
export DEVO_RO_ROLL='[["1", ["7"]], ["7", ["11", "14", "19", "30", "33", "38", "42", "46"]], ["53", ["57"]], ["57", ["61", "70", "75", "80", "86", "93"]], ["75", ["80", "86", "93"]], ["80", ["86", "93"]]]'
export DEVO_RO_TARGETS=7,11,46,57,61,80,86,93 DEVO_RO_WEIGHTS=model_0.9999.pt DEVO_RO_DIRECT=0 DEVO_RO_DUMP=1 OPENBLAS_NUM_THREADS=8
# step 2 of methods/5_02_*.md: age genes ranked on the training mice only (the dump of step 3 of methods/5_02_*.md needs the top 16)
DEVO_AG_DATA_ROOT=$DEVO_RO_ROOT DEVO_AG_IN=$OUT DEVO_AG_RANK_ONLY=1 $PY $S/136_aging_gene_rescore.py
export DEVO_RO_AGE_RANK=$OUT/age_gene_ranking.csv
# step 3 of methods/5_02_*.md: linear regression alone (fills the cache), then every arm
DEVO_RO_RUNS= DEVO_RO_GPU=$GPU DEVO_RO_OUT=$OUT/lr_only $PY $HERE/134_aging_rollout_eval.py
for a in "${ARMS[@]}"; do
  DEVO_RO_RUNS=aging_h5ct_latent_$a DEVO_RO_GPU=$GPU DEVO_RO_OUT=$OUT/aging_h5ct_latent_$a $PY $HERE/134_aging_rollout_eval.py
  [ -s "$OUT/aging_h5ct_latent_$a/niche_means.pkl" ] && [ -s "$OUT/aging_h5ct_latent_$a/rollout_dump.pkl" ] || { echo "no rollout output for $a"; exit 1; }
done
# step 4 of methods/5_02_*.md: scores per (rollout, target, group) for the arms of this call
ARMLIST=$(printf "aging_h5ct_latent_%s," "${ARMS[@]}")
DEVO_AG_DATA_ROOT=$DEVO_RO_ROOT DEVO_AG_IN=$OUT DEVO_AG_ARMS=${ARMLIST%,} $PY $S/136_aging_gene_rescore.py
echo "aging inference DONE -> $W/$OUT"
